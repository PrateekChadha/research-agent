from __future__ import annotations

import asyncio
import logging
from typing import Any

import jsonschema
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI
from langgraph.graph import END, StateGraph

from agent.state import DataAgentState, DataRow, DomainSearchPlan, ExecutionError, normalize_plan
from mcpclient.client import get_client
from mcpclient.registry import get_registry

logger = logging.getLogger(__name__)

DOMAIN = "data"


async def plan_node(state: DataAgentState) -> dict:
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
        SystemMessage(content="""You are a SQLite query planner.
Use read_query for SELECT statements. Use list_tables to discover schema first if unsure.
Write safe, read-only SQL unless the user explicitly asks to store/save data.
Never use DROP, TRUNCATE or DELETE unless explicitly requested.
Limit SELECT results with 'LIMIT 10' to avoid large payloads."""),
        HumanMessage(content=f"Query: {state['query']}\n\nAvailable tools:\n{tool_descriptions}"),
    ])

    return {"plan": normalize_plan(plan.model_dump())}


async def validate_node(state: DataAgentState) -> dict:
    plan = state.get("plan", {})
    registry = get_registry()
    tool_map = {t.name: t for t in registry.get_tools(DOMAIN)}
    errors: list[ExecutionError] = []

    for tool_name, args in plan.get("tool_arguments", {}).items():
        if tool_name not in tool_map:
            errors.append(ExecutionError(domain=DOMAIN, tool=tool_name, error=f"unknown tool: {tool_name}"))
            continue
        # Block destructive SQL
        sql = str(args.get("query", "")).upper()
        for forbidden in ("DROP ", "TRUNCATE ", "DELETE FROM", "ALTER TABLE"):
            if forbidden in sql:
                errors.append(ExecutionError(
                    domain=DOMAIN, tool=tool_name,
                    error=f"destructive SQL blocked: {forbidden}",
                ))
        try:
            jsonschema.validate(instance=args, schema=tool_map[tool_name].input_schema)
        except jsonschema.ValidationError as exc:
            errors.append(ExecutionError(domain=DOMAIN, tool=tool_name, error=exc.message))

    return {"errors": errors} if errors else {}


async def execute_node(state: DataAgentState) -> dict:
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
                    all_raw.append({
                        "tool":  tool,
                        "args":  tool_args.get(tool, {}),
                        "result": result,
                    })

    return {"raw_results": all_raw, "errors": errors}


async def normalize_node(state: DataAgentState) -> dict:
    results: list[DataRow] = []

    for item in state.get("raw_results", []):
        tool   = item.get("tool", "")
        result = item.get("result", [])
        args   = item.get("args", {})

        rows: list[dict] = []
        for entry in (result if isinstance(result, list) else [result]):
            if isinstance(entry, dict):
                rows.append(entry)
            elif isinstance(entry, str):
                rows.append({"value": entry})

        results.append(DataRow(
            table = "result",
            rows  = rows,
            query = args.get("query", tool),
        ))

    return {"data_results": results}


def _build() -> Any:
    g = StateGraph(DataAgentState)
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
    g = StateGraph(DataAgentState)
    g.add_node("plan",     plan_node)
    g.add_node("validate", validate_node)
    g.set_entry_point("plan")
    g.add_edge("plan",     "validate")
    g.add_edge("validate", END)
    return g.compile()


DATA_SUBGRAPH = _build()
PLAN_ONLY_SUBGRAPH = _build_plan_only()
