from __future__ import annotations

import asyncio
import logging
from typing import Any

import jsonschema
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI
from langgraph.graph import END, StateGraph

from agent.state import CodeAgentState, CodeResult, DomainSearchPlan, ExecutionError, normalize_plan
from mcpclient.client import get_client
from mcpclient.registry import get_registry

logger = logging.getLogger(__name__)

DOMAIN = "code"


async def plan_node(state: CodeAgentState) -> dict:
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
        SystemMessage(content="""You are a GitHub search planner.
Use search_repositories for finding repos by keyword or topic.
Use get_file_contents only when you have an exact owner/repo/path.
Limit per_page to 5 to avoid large payloads.
Put independent calls in the same parallel batch."""),
        HumanMessage(content=f"Query: {state['query']}\n\nAvailable tools:\n{tool_descriptions}"),
    ])

    return {"plan": normalize_plan(plan.model_dump())}


async def validate_node(state: CodeAgentState) -> dict:
    plan = state.get("plan", {})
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
            errors.append(ExecutionError(domain=DOMAIN, tool=tool_name, error=exc.message))

    return {"errors": errors} if errors else {}


async def execute_node(state: CodeAgentState) -> dict:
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


async def normalize_node(state: CodeAgentState) -> dict:
    results: list[CodeResult] = []

    for item in state.get("raw_results", []):
        if isinstance(item, dict):
            # GitHub search_repositories response shape
            if "full_name" in item:
                results.append(CodeResult(
                    repo        = item.get("full_name", ""),
                    description = item.get("description", ""),
                    url         = item.get("html_url", ""),
                    language    = item.get("language"),
                    stars       = item.get("stargazers_count"),
                ))
            # Nested items array from GitHub API
            elif "items" in item:
                for repo in item["items"][:5]:
                    results.append(CodeResult(
                        repo        = repo.get("full_name", ""),
                        description = repo.get("description", ""),
                        url         = repo.get("html_url", ""),
                        language    = repo.get("language"),
                        stars       = repo.get("stargazers_count"),
                    ))
        elif isinstance(item, str):
            results.append(CodeResult(repo="result", description=item[:300]))

    return {"code_results": results}


def _build() -> Any:
    g = StateGraph(CodeAgentState)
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
    g = StateGraph(CodeAgentState)
    g.add_node("plan",     plan_node)
    g.add_node("validate", validate_node)
    g.set_entry_point("plan")
    g.add_edge("plan",     "validate")
    g.add_edge("validate", END)
    return g.compile()


CODE_SUBGRAPH = _build()
PLAN_ONLY_SUBGRAPH = _build_plan_only()
