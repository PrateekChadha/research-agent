from __future__ import annotations

import asyncio
import logging
from typing import Any, Literal

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, StateGraph
from langgraph.types import interrupt
from pydantic import BaseModel

from agent.state import ResearchState
from agent.subgraphs import web_agent, data_agent, code_agent
from agent.subgraphs.web_agent  import WEB_SUBGRAPH
from agent.subgraphs.file_agent import FILE_SUBGRAPH
from agent.subgraphs.data_agent import DATA_SUBGRAPH
from agent.subgraphs.code_agent import CODE_SUBGRAPH

logger = logging.getLogger(__name__)


# ── Plan-only subgraphs (plan + validate, no tool calls) per domain ───────────

# The file domain is intentionally absent: it runs as an autonomous ReAct agent
# and does not participate in the plan/approve (HITL) stage.
_PLAN_ONLY = {
    "web":  web_agent.PLAN_ONLY_SUBGRAPH,
    "data": data_agent.PLAN_ONLY_SUBGRAPH,
    "code": code_agent.PLAN_ONLY_SUBGRAPH,
}

_EXEC = {
    "web":  WEB_SUBGRAPH,
    "file": FILE_SUBGRAPH,
    "data": DATA_SUBGRAPH,
    "code": CODE_SUBGRAPH,
}


# ── Query analysis schema ─────────────────────────────────────────────────────

class QueryAnalysis(BaseModel):
    required_domains: list[Literal["web", "file", "data", "code"]]
    reasoning: str


# ── Node: Understand query ────────────────────────────────────────────────────

async def understand_query_node(state: ResearchState) -> dict:
    llm = ChatOpenAI(model="gpt-4o", temperature=0).with_structured_output(QueryAnalysis)

    analysis: QueryAnalysis = await llm.ainvoke([
        SystemMessage(content="""You are a research query router.
Identify which data domains are needed to answer the query:
  - web:  searching the internet for current/up-to-date information
  - file: reading or writing local notes and markdown files
  - data: querying structured data stored in a local SQLite database
  - code: searching GitHub repositories, issues and code

Select ALL domains that are relevant. Multiple domains can be selected.
Most queries need only 1 or 2 domains."""),
        HumanMessage(content=state["query"]),
    ])

    logger.info("Domains identified: %s", analysis.required_domains)
    return {"required_domains": analysis.required_domains}


# ── Node: Plan domains (HITL stage 1 — build plans, no execution) ─────────────

async def plan_domains_node(state: ResearchState) -> dict:
    domains = [d for d in state["required_domains"] if d in _PLAN_ONLY]
    if not domains:
        return {"domain_plans": {}}

    async def _plan(domain: str) -> tuple[str, dict]:
        result = await _PLAN_ONLY[domain].ainvoke({"query": state["query"]})
        return domain, {
            "plan":   result.get("plan", {}),
            "errors": [e.model_dump() for e in result.get("errors", [])],
        }

    pairs = await asyncio.gather(*[_plan(d) for d in domains])
    plans = {domain: payload for domain, payload in pairs}
    logger.info("Planned domains: %s", list(plans.keys()))
    return {"domain_plans": plans}


# ── Node: Await human approval (HITL interrupt) ───────────────────────────────

async def await_approval_node(state: ResearchState) -> dict:
    decision = interrupt({
        "type":    "plan_approval",
        "query":   state["query"],
        "domains": state["required_domains"],
        "plans":   state.get("domain_plans", {}),
    })
    # decision = {"action": "approve"|"edit"|"reject", "plans": {domain: plan_dict}}
    if not isinstance(decision, dict):
        decision = {"action": "approve"}

    action = decision.get("action", "approve")
    update: dict = {"approval": decision}

    if action == "edit" and isinstance(decision.get("plans"), dict):
        merged = dict(state.get("domain_plans", {}))
        for domain, plan in decision["plans"].items():
            if domain in merged:
                merged[domain] = {**merged[domain], "plan": plan}
        update["domain_plans"] = merged

    logger.info("Approval decision: %s", action)
    return update


# ── Routing after approval ─────────────────────────────────────────────────────

_DOMAIN_TO_NODE = {
    "web":  "web_search",
    "file": "file_search",
    "data": "data_search",
    "code": "code_search",
}


def route_to_domains(state: ResearchState) -> list[str] | str:
    """
    After approval: fan out to execution nodes for each required domain.
    Rejection or no domains → skip straight to response generation.
    """
    approval = state.get("approval") or {}
    if approval.get("action") == "reject":
        return "generate_response"

    nodes = [
        _DOMAIN_TO_NODE[d]
        for d in state["required_domains"]
        if d in _DOMAIN_TO_NODE
    ]
    if not nodes:
        return "generate_response"
    return nodes if len(nodes) > 1 else nodes[0]


# ── Domain runner nodes (execute approved plan) ───────────────────────────────

def _preset(state: ResearchState, domain: str) -> dict:
    return state.get("domain_plans", {}).get(domain, {}).get("plan", {}) or {}


async def run_web_agent(state: ResearchState) -> dict:
    result = await WEB_SUBGRAPH.ainvoke(
        {"query": state["query"], "preset_plan": _preset(state, "web")}
    )
    return {"web_results": result.get("web_results", []), "errors": result.get("errors", [])}


async def run_file_agent(state: ResearchState) -> dict:
    # File runs as an autonomous ReAct agent — no preset plan / approval.
    result = await FILE_SUBGRAPH.ainvoke({"query": state["query"]})
    return {
        "file_results": result.get("file_results", []),
        "errors":       result.get("errors", []),
        "tool_trace":   result.get("tool_trace", []),
    }


async def run_data_agent(state: ResearchState) -> dict:
    result = await DATA_SUBGRAPH.ainvoke(
        {"query": state["query"], "preset_plan": _preset(state, "data")}
    )
    return {"data_results": result.get("data_results", []), "errors": result.get("errors", [])}


async def run_code_agent(state: ResearchState) -> dict:
    result = await CODE_SUBGRAPH.ainvoke(
        {"query": state["query"], "preset_plan": _preset(state, "code")}
    )
    return {"code_results": result.get("code_results", []), "errors": result.get("errors", [])}


# ── Generate response node ────────────────────────────────────────────────────

async def generate_response_node(state: ResearchState) -> dict:
    approval = state.get("approval") or {}
    if approval.get("action") == "reject":
        return {"final_response": "Research was cancelled by the user before execution."}

    llm = ChatOpenAI(model="gpt-4o", temperature=0.3)

    context_parts: list[str] = []

    if state.get("web_results"):
        lines = "\n".join(
            f"  • {r.title}: {r.snippet}  [{r.url}]"
            for r in state["web_results"]
        )
        context_parts.append(f"WEB SEARCH RESULTS:\n{lines}")

    if state.get("file_results"):
        lines = "\n".join(
            f"  • [{r.action}] {r.path}:\n    {r.content[:300]}"
            for r in state["file_results"]
        )
        context_parts.append(f"LOCAL FILE RESULTS:\n{lines}")

    if state.get("data_results"):
        lines = "\n".join(
            f"  • {r.query}: {r.rows[:5]}"
            for r in state["data_results"]
        )
        context_parts.append(f"DATABASE RESULTS:\n{lines}")

    if state.get("code_results"):
        lines = "\n".join(
            f"  • {r.repo} ({r.language or '?'}, ⭐{r.stars or 0}): {r.description}  [{r.url}]"
            for r in state["code_results"]
        )
        context_parts.append(f"GITHUB REPOS:\n{lines}")

    errors = state.get("errors", [])
    if errors:
        failed = {e.domain for e in errors}
        context_parts.append(
            f"NOTE: The following domains returned errors: {', '.join(failed)}. "
            f"Results shown are partial."
        )

    if not context_parts:
        return {"final_response": "No results found across any data source for your query."}

    response = await llm.ainvoke([
        SystemMessage(content="""Answer the user's question based only on the research results provided.
Be concise. Cite sources (URLs, file paths, repo names) where relevant.
If results are partial, say so clearly."""),
        HumanMessage(content=f"Question: {state['query']}\n\n{'\\n\\n'.join(context_parts)}"),
    ])

    return {"final_response": response.content}


# ── Build the supervisor graph ────────────────────────────────────────────────

def build_supervisor() -> Any:
    g = StateGraph(ResearchState)

    g.add_node("understand_query",  understand_query_node)
    g.add_node("plan_domains",      plan_domains_node)
    g.add_node("await_approval",    await_approval_node)
    g.add_node("web_search",        run_web_agent)
    g.add_node("file_search",       run_file_agent)
    g.add_node("data_search",       run_data_agent)
    g.add_node("code_search",       run_code_agent)
    g.add_node("generate_response", generate_response_node)

    g.set_entry_point("understand_query")
    g.add_edge("understand_query", "plan_domains")
    g.add_edge("plan_domains",     "await_approval")

    # After approval: fan out to execution (list → parallel), or short-circuit
    # to generate_response on rejection / no domains.
    g.add_conditional_edges(
        "await_approval",
        route_to_domains,
        {
            "web_search":        "web_search",
            "file_search":       "file_search",
            "data_search":       "data_search",
            "code_search":       "code_search",
            "generate_response": "generate_response",
        },
    )

    # All domain nodes converge on generate_response
    for node in ["web_search", "file_search", "data_search", "code_search"]:
        g.add_edge(node, "generate_response")

    g.add_edge("generate_response", END)

    # interrupt() requires a checkpointer. MemorySaver for dev — swap to a
    # persistent saver (e.g. Postgres) for production/AWS.
    return g.compile(checkpointer=MemorySaver())


# Compiled once at import time
SUPERVISOR = build_supervisor()
