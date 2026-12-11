from __future__ import annotations

import json
import logging
from typing import Any

from langchain.agents import create_agent
from langchain_core.messages import HumanMessage
from langchain_core.tools import StructuredTool
from langchain_openai import ChatOpenAI
from langgraph.errors import GraphRecursionError
from langgraph.graph import END, StateGraph

from agent.state import ExecutionError, FileAgentState, FileResult, ToolCall
from mcpclient.client import get_client
from mcpclient.registry import get_registry

logger = logging.getLogger(__name__)

DOMAIN = "file"

# recursion_limit = 2*N + 1 super-steps for N tool-calling iterations (N=5).
_RECURSION_LIMIT = 11

SYSTEM_PROMPT = """You are a filesystem agent. To answer a question, first list or
search the directory to find exact paths, then read the relevant file(s), then
answer from their contents. Use list_directory with path="." to enumerate the
available files. Read a file using its root-relative path (e.g. "python_tips.md").

When the question is about a TOPIC or SUBJECT (e.g. "notes about RAG"), do not rely
on filename matching alone — the topic is usually INSIDE a file, not in its name.
In that case: list the directory, then read the candidate files and inspect their
contents before answering.

Writes are allowed only when the user explicitly asks to create or modify a file."""


def _to_file_result(tool: str, args: dict, result: list[Any]) -> FileResult:
    content = result[0] if result else ""
    if isinstance(content, (dict, list)):
        content = str(content)

    if "write" in tool:
        return FileResult(path=args.get("path", "unknown"), content=str(content), action="written")
    if "list" in tool or "directory" in tool:
        return FileResult(path=args.get("path", "."), content=str(content), action="listed")
    return FileResult(path=args.get("path", "unknown"), content=str(content)[:2000], action="read")


async def react_node(state: FileAgentState) -> dict:
    registry = get_registry()
    tool_defs = registry.get_tools(DOMAIN)
    if not tool_defs:
        return {"errors": [ExecutionError(domain=DOMAIN, tool="none", error="no tools in registry")]}

    collected: list[dict] = []
    results: list[FileResult] = []
    errors: list[ExecutionError] = []

    # ONE session kept open across the entire ReAct loop. Opening/closing per tool
    # call would spin up a new _LoopWorker thread per step and reintroduce the
    # anyio "cancel scope in a different task" crash. See CLAUDE.md.
    async with get_client(DOMAIN) as client:
        def _make_tool(td: Any) -> StructuredTool:
            async def _run(**kwargs: Any) -> str:
                logger.info("file ReAct → %s(%s)", td.name, kwargs)
                result = await client.call_tool(td.name, kwargs)
                logger.info("file ReAct ← %s returned %d item(s)", td.name, len(result) if result else 0)
                collected.append({"tool": td.name, "args": kwargs, "result": result})
                return json.dumps(result, default=str) if result else "(empty result)"

            return StructuredTool.from_function(
                coroutine=_run,
                name=td.name,
                description=td.description,
                args_schema=td.input_schema or {"type": "object", "properties": {}},
            )

        tools = [_make_tool(td) for td in tool_defs]
        llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
        agent = create_agent(model=llm, tools=tools, system_prompt=SYSTEM_PROMPT)

        answer = ""
        try:
            out = await agent.ainvoke(
                {"messages": [HumanMessage(content=state["query"])]},
                config={"recursion_limit": _RECURSION_LIMIT},
            )
            last = out["messages"][-1] if out.get("messages") else None
            answer = getattr(last, "content", "") or ""
        except GraphRecursionError:
            errors.append(ExecutionError(
                domain=DOMAIN, tool="react",
                error="max iterations (5) reached without a final answer",
            ))
        except Exception as exc:  # noqa: BLE001 — surface as partial result
            logger.warning("file ReAct agent failed: %s", exc)
            errors.append(ExecutionError(domain=DOMAIN, tool="react", error=str(exc)))

    for item in collected:
        results.append(_to_file_result(item["tool"], item["args"], item["result"]))

    if answer:
        results.append(FileResult(path="answer", content=str(answer), action="read"))

    trace = [ToolCall(domain=DOMAIN, tool=item["tool"], args=item["args"]) for item in collected]
    return {"file_results": results, "errors": errors, "tool_trace": trace}


def _build() -> Any:
    g = StateGraph(FileAgentState)
    g.add_node("react", react_node)
    g.set_entry_point("react")
    g.add_edge("react", END)
    return g.compile()


FILE_SUBGRAPH = _build()
