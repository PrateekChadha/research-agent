from __future__ import annotations

import logging
import os
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Optional

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel

load_dotenv()

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(name)s  %(message)s",
)
logger = logging.getLogger(__name__)

STATIC_DIR = Path(__file__).parent / "static"


# ── Lifespan: load MCP capability registry once at startup ────────────────────

@asynccontextmanager
async def lifespan(app: FastAPI):
    from mcpclient.registry import initialize_registry

    logger.info("Initialising MCP capability registry...")

    # data + code are in-process (always available).
    # web + file are real MCP servers over HTTP — loaded if reachable.
    domains: list[str] = ["data", "code"]
    if os.getenv("WEB_MCP_URL") or os.getenv("BRAVE_API_KEY"):
        domains.append("web")
    if os.getenv("FILE_MCP_URL") or os.path.isdir(os.getenv("NOTES_DIR", "./data/notes")):
        domains.append("file")

    await initialize_registry(domains=domains)
    logger.info("Registry ready. Active domains: %s", domains)
    yield


app = FastAPI(
    title="Research Agent",
    description="Hierarchical multi-agent research assistant (LangGraph + MCP over HTTP) with human-in-the-loop plan approval",
    version="2.0.0",
    lifespan=lifespan,
)


# ── Request / response models ─────────────────────────────────────────────────

class ResearchRequest(BaseModel):
    query: str

    model_config = {
        "json_schema_extra": {
            "examples": [
                {"query": "Find recent Python LangGraph tutorials on the web"},
                {"query": "Search GitHub for open source RAG projects in Python"},
                {"query": "What notes do I have saved locally about AI?"},
                {"query": "Show me all topics in my research database"},
            ]
        }
    }


class ResumeRequest(BaseModel):
    action: str = "approve"             # "approve" | "edit" | "reject"
    plans: Optional[dict] = None        # {domain: plan_dict} when action == "edit"


class SourceCounts(BaseModel):
    web:  int = 0
    file: int = 0
    data: int = 0
    code: int = 0


class ApprovalResponse(BaseModel):
    status:    str = "awaiting_approval"
    thread_id: str
    query:     str
    domains:   list[str]
    plans:     dict


class ResearchResponse(BaseModel):
    status:         str = "complete"
    query:          str
    response:       str
    domains_used:   list[str]
    source_counts:  SourceCounts
    tool_trace:     list[dict] = []
    errors:         list[dict]


# ── Helpers ────────────────────────────────────────────────────────────────────

def _config(thread_id: str) -> dict:
    return {"configurable": {"thread_id": thread_id}, "recursion_limit": 30}


def _extract_interrupt(result: dict) -> Optional[dict]:
    """Return the interrupt payload if the graph paused, else None."""
    interrupts = result.get("__interrupt__")
    if not interrupts:
        return None
    first = interrupts[0]
    return getattr(first, "value", first)


def _final_response(query: str, result: dict) -> ResearchResponse:
    errors = [
        e.model_dump() if hasattr(e, "model_dump") else e
        for e in result.get("errors", [])
    ]
    trace = [
        t.model_dump() if hasattr(t, "model_dump") else t
        for t in result.get("tool_trace", [])
    ]
    return ResearchResponse(
        query        = query,
        response     = result.get("final_response", "No response generated."),
        domains_used = result.get("required_domains", []),
        source_counts = SourceCounts(
            web  = len(result.get("web_results",  [])),
            file = len(result.get("file_results", [])),
            data = len(result.get("data_results", [])),
            code = len(result.get("code_results", [])),
        ),
        tool_trace = trace,
        errors = errors,
    )


# ── Routes ────────────────────────────────────────────────────────────────────

@app.post("/research", response_model=None)
async def research(req: ResearchRequest) -> Any:
    """
    Start a research run. The agent plans which tools to call, then PAUSES for
    human approval (HITL). Returns an ApprovalResponse with a thread_id — call
    POST /research/{thread_id}/resume to approve/edit/reject and get the answer.
    If no domains are needed the final answer is returned directly.
    """
    if not req.query.strip():
        raise HTTPException(status_code=400, detail="Query must not be empty")

    from agent.supervisor import SUPERVISOR

    thread_id = uuid.uuid4().hex
    logger.info("Query received (thread %s): %s", thread_id, req.query)

    result = await SUPERVISOR.ainvoke(
        {
            "query":            req.query,
            "required_domains": [],
            "domain_plans":     {},
            "approval":         None,
            "web_results":      [],
            "file_results":     [],
            "data_results":     [],
            "code_results":     [],
            "errors":           [],
            "tool_trace":       [],
            "final_response":   None,
            "messages":         [],
        },
        config=_config(thread_id),
    )

    payload = _extract_interrupt(result)
    if payload is not None:
        return ApprovalResponse(
            thread_id = thread_id,
            query     = req.query,
            domains   = payload.get("domains", []),
            plans     = payload.get("plans", {}),
        )

    # No interrupt (e.g. no domains required) → already final.
    return _final_response(req.query, result)


@app.post("/research/{thread_id}/resume", response_model=ResearchResponse)
async def resume(thread_id: str, req: ResumeRequest) -> ResearchResponse:
    """Resume a paused run with the human's decision (approve / edit / reject)."""
    from langgraph.types import Command
    from agent.supervisor import SUPERVISOR

    if req.action not in {"approve", "edit", "reject"}:
        raise HTTPException(status_code=400, detail="action must be approve, edit or reject")

    logger.info("Resuming thread %s with action=%s", thread_id, req.action)

    decision: dict = {"action": req.action}
    if req.action == "edit":
        decision["plans"] = req.plans or {}

    try:
        result = await SUPERVISOR.ainvoke(
            Command(resume=decision),
            config=_config(thread_id),
        )
    except Exception as exc:
        logger.exception("Resume failed for thread %s", thread_id)
        raise HTTPException(status_code=400, detail=f"Could not resume run: {exc}") from exc

    return _final_response(result.get("query", ""), result)


@app.get("/health")
async def health() -> dict:
    from mcpclient.registry import get_registry
    reg = get_registry()
    return {"status": "ok", "registry_loaded": reg.all_domains_loaded()}


@app.get("/domains")
async def list_domains() -> dict:
    """Return all loaded tools grouped by domain."""
    from mcpclient.registry import get_registry
    reg = get_registry()
    return {
        domain: [
            {"name": t.name, "description": t.description}
            for t in reg.get_tools(domain)
        ]
        for domain in ["web", "file", "data", "code"]
    }


@app.get("/")
async def index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


# ── Entry point ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="127.0.0.1", port=8000, reload=False)
