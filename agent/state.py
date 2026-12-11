from __future__ import annotations

from operator import add
from typing import Annotated, Any, Optional

from langgraph.graph.message import add_messages
from pydantic import BaseModel, Field
from typing_extensions import TypedDict


# ── Result models returned by each domain agent ───────────────────────────────

class WebSearchResult(BaseModel):
    title:   str = ""
    url:     str = ""
    snippet: str = ""
    source:  str = "brave"


class FileResult(BaseModel):
    path:    str
    content: str
    action:  str = "read"   # "read" | "written" | "listed"


class DataRow(BaseModel):
    table: str
    rows:  list[dict] = Field(default_factory=list)
    query: str = ""


class CodeResult(BaseModel):
    repo:        str
    description: str = ""
    url:         str = ""
    language:    Optional[str] = None
    stars:       Optional[int] = None


class ExecutionError(BaseModel):
    domain: str
    tool:   str = "unknown"
    error:  str


class ToolCall(BaseModel):
    """A single tool invocation actually executed by an agent (for the UI trace)."""
    domain: str
    tool:   str
    args:   dict = Field(default_factory=dict)


# ── Shared parent-graph state ─────────────────────────────────────────────────

class ResearchState(TypedDict):
    # ── input ──────────────────────────────────────────────────────────────
    query: str

    # ── routing (set by understand_query node) ─────────────────────────────
    required_domains: list[str]   # e.g. ["web", "file"]

    # ── HITL: per-domain plans produced before execution, and the human's
    #    approval decision ({"action": "approve"|"edit"|"reject", "plans": {...}})
    domain_plans: dict[str, dict]
    approval: Optional[dict]

    # ── domain results ─────────────────────────────────────────────────────
    # Annotated[list, add] allows parallel domain agents to safely append
    # their results without an InvalidUpdateError.
    web_results:  Annotated[list[WebSearchResult], add]
    file_results: Annotated[list[FileResult],      add]
    data_results: Annotated[list[DataRow],         add]
    code_results: Annotated[list[CodeResult],      add]
    errors:       Annotated[list[ExecutionError],  add]

    # ── tool-call trace (what each agent actually executed) ──────────────────
    tool_trace:   Annotated[list[ToolCall],        add]

    # ── output ─────────────────────────────────────────────────────────────
    final_response: Optional[str]

    # ── conversation history ───────────────────────────────────────────────
    messages: Annotated[list, add_messages]


# ── Per-subgraph state TypedDicts ─────────────────────────────────────────────
# Each domain agent has its own private state; only result fields flow back
# to the parent graph.

class WebAgentState(TypedDict):
    query:       str
    preset_plan: dict
    plan:        dict
    raw_results: list
    web_results: Annotated[list[WebSearchResult], add]
    errors:      Annotated[list[ExecutionError],  add]


class FileAgentState(TypedDict):
    query:        str
    preset_plan:  dict
    plan:         dict
    raw_results:  list
    file_results: Annotated[list[FileResult],     add]
    errors:       Annotated[list[ExecutionError], add]
    tool_trace:   Annotated[list[ToolCall],       add]


class DataAgentState(TypedDict):
    query:        str
    preset_plan:  dict
    plan:         dict
    raw_results:  list
    data_results: Annotated[list[DataRow],        add]
    errors:       Annotated[list[ExecutionError], add]


class CodeAgentState(TypedDict):
    query:        str
    preset_plan:  dict
    plan:         dict
    raw_results:  list
    code_results: Annotated[list[CodeResult],     add]
    errors:       Annotated[list[ExecutionError], add]


# ── LLM planning output schema (shared by all domain agents) ─────────────────

class DomainSearchPlan(BaseModel):
    selected_tools:  list[str]
    # tool_name → args. Declared open (dict[str, Any]) because the planner LLM
    # sometimes emits a flat {arg: value} map instead of {tool: {args}}; the
    # subgraph plan_node normalizes it back to the nested shape.
    tool_arguments:  dict[str, Any] = Field(default_factory=dict)
    execution_order: list[list[str]] = Field(default_factory=list)
    reasoning:       str = ""


def normalize_plan(plan: dict) -> dict:
    """
    Coerce a planner-produced plan into the canonical shape:
    tool_arguments must be {tool_name: {args}}. The LLM sometimes flattens it to
    {arg_name: value} (args for the single selected tool), which we re-nest here.
    Also backfills execution_order from selected_tools when missing.
    """
    selected = plan.get("selected_tools") or []
    args = plan.get("tool_arguments") or {}

    # Re-nest a flat {arg: value} map under the single selected tool.
    looks_flat = args and not any(isinstance(v, dict) for v in args.values())
    if looks_flat and len(selected) == 1:
        args = {selected[0]: args}
    elif looks_flat and not selected:
        args = {}

    # Drop any non-dict leftovers so downstream code can rely on the shape.
    args = {k: v for k, v in args.items() if isinstance(v, dict)}

    plan["tool_arguments"] = args
    if not plan.get("execution_order"):
        plan["execution_order"] = [selected] if selected else [list(args.keys())]
    return plan
