from __future__ import annotations

import asyncio
import logging
from typing import Any

import jsonschema
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI
from langgraph.graph import END, StateGraph

from agent.state import DomainSearchPlan, ExecutionError, WebAgentState, WebSearchResult, normalize_plan
from mcpclient.client import get_client
from mcpclient.registry import get_registry

logger = logging.getLogger(__name__)

DOMAIN = "web"


# ── Node 1: Plan ─────────────────────────────────────────────────────────────

async def plan_node(state: WebAgentState) -> dict:
    if state.get("preset_plan"):
        return {"plan": state["preset_plan"]}

    registry = get_registry()
    tools = registry.filter_relevant(state["query"], domain=DOMAIN, top_k=4)

    if not tools:
        return {"errors": [ExecutionError(domain=DOMAIN, tool="none", error="no tools in registry")]}

    tool_descriptions = "\n".join(
        f"- **{t.name}**: {t.description}\n  Schema: {t.input_schema}"
        for t in tools
    )

    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0).with_structured_output(DomainSearchPlan, method="function_calling")
    plan: DomainSearchPlan = await llm.ainvoke([
        SystemMessage(content="""You are a web search planner.
For general or open-web queries ("search the web about X", "find details about X"),
use brave_web_search — it is the default for finding pages on any topic.
Only use a specialized tool (news/image/video/local) when the query clearly asks for it.
Select 1-2 tools maximum. Always use 'count' or 'num_results' set to 5 to limit results.
Put all independent tool calls in the same parallel batch.
Do not add extra fields beyond what the tool schema requires."""),
        HumanMessage(content=f"Query: {state['query']}\n\nAvailable tools:\n{tool_descriptions}"),
    ])

    return {"plan": normalize_plan(plan.model_dump())}


# ── Node 2: Validate ─────────────────────────────────────────────────────────

async def validate_node(state: WebAgentState) -> dict:
    plan = state.get("plan", {})
    if not plan:
        return {"errors": [ExecutionError(domain=DOMAIN, tool="none", error="empty plan")]}

    registry = get_registry()
    tool_map = {t.name: t for t in registry.get_tools(DOMAIN)}
    errors: list[ExecutionError] = []

    for tool_name, args in plan.get("tool_arguments", {}).items():
        if tool_name not in tool_map:
            errors.append(ExecutionError(domain=DOMAIN, tool=tool_name, error=f"unknown tool: {tool_name}"))
            continue
        try:
            jsonschema.validate(instance=args, schema=tool_map[tool_name].input_schema)
        except jsonschema.ValidationError as exc:
            errors.append(ExecutionError(domain=DOMAIN, tool=tool_name, error=str(exc.message)))

    return {"errors": errors} if errors else {}


# ── Node 3: Execute ───────────────────────────────────────────────────────────

async def execute_node(state: WebAgentState) -> dict:
    plan = state.get("plan", {})
    if not plan or state.get("errors"):
        return {}

    all_raw: list[Any] = []
    errors: list[ExecutionError] = []

    tool_args = plan.get("tool_arguments", {})
    default_order = [plan.get("selected_tools") or list(tool_args.keys())]

    async with get_client(DOMAIN) as client:
        for batch in plan.get("execution_order") or default_order:
            tasks = [client.call_tool(tool, tool_args.get(tool, {})) for tool in batch]
            results = await asyncio.gather(*tasks, return_exceptions=True)
            for tool, result in zip(batch, results):
                if isinstance(result, Exception):
                    errors.append(ExecutionError(domain=DOMAIN, tool=tool, error=str(result)))
                else:
                    all_raw.extend(result if isinstance(result, list) else [result])

    return {"raw_results": all_raw, "errors": errors}


# ── Node 4: Normalize ─────────────────────────────────────────────────────────

async def normalize_node(state: WebAgentState) -> dict:
    results: list[WebSearchResult] = []

    for item in state.get("raw_results", []):
        if isinstance(item, dict):
            # Brave returns: {"title": ..., "url": ..., "description": ...}
            results.append(WebSearchResult(
                title   = item.get("title", ""),
                url     = item.get("url", ""),
                snippet = item.get("description", item.get("snippet", "")),
            ))
        elif isinstance(item, str) and item.strip():
            results.append(WebSearchResult(snippet=item))

    return {"web_results": results}


# ── Graph ─────────────────────────────────────────────────────────────────────

def _build() -> Any:
    g = StateGraph(WebAgentState)
    g.add_node("plan",      plan_node)
    g.add_node("validate",  validate_node)
    g.add_node("execute",   execute_node)
    g.add_node("normalize", normalize_node)

    g.set_entry_point("plan")
    g.add_edge("plan",      "validate")
    g.add_edge("validate",  "execute")
    g.add_edge("execute",   "normalize")
    g.add_edge("normalize", END)
    return g.compile()


def _build_plan_only() -> Any:
    g = StateGraph(WebAgentState)
    g.add_node("plan",     plan_node)
    g.add_node("validate", validate_node)
    g.set_entry_point("plan")
    g.add_edge("plan",     "validate")
    g.add_edge("validate", END)
    return g.compile()


# Compiled once at import time — never inside a node
WEB_SUBGRAPH = _build()
PLAN_ONLY_SUBGRAPH = _build_plan_only()
