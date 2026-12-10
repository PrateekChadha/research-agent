"""
Basic smoke tests — run with: pytest tests/test_agents.py -v
No real MCP servers needed — tests mock the registry and MCP calls.
"""
from __future__ import annotations

import asyncio
import pytest
from unittest.mock import AsyncMock, patch, MagicMock

from agent.state import (
    WebSearchResult, FileResult, DataRow, CodeResult,
    ExecutionError, ResearchState,
)


# ── Fixtures ──────────────────────────────────────────────────────────────────

@pytest.fixture
def sample_web_result():
    return WebSearchResult(
        title="LangGraph Tutorial",
        url="https://example.com/langgraph",
        snippet="A complete guide to building agents with LangGraph",
    )


@pytest.fixture
def sample_file_result():
    return FileResult(path="./data/notes/ai_research.md", content="# AI Research Notes\n...")


@pytest.fixture
def sample_code_result():
    return CodeResult(
        repo="langchain-ai/langgraph",
        description="Build resilient language agents as graphs",
        url="https://github.com/langchain-ai/langgraph",
        language="Python",
        stars=5000,
    )


# ── Model tests ───────────────────────────────────────────────────────────────

def test_web_result_model(sample_web_result):
    assert sample_web_result.title == "LangGraph Tutorial"
    assert sample_web_result.source == "brave"


def test_execution_error_model():
    err = ExecutionError(domain="web", tool="brave_web_search", error="timeout")
    assert err.domain == "web"
    assert "timeout" in err.error


def test_research_state_defaults():
    state: ResearchState = {
        "query": "test",
        "required_domains": [],
        "web_results": [],
        "file_results": [],
        "data_results": [],
        "code_results": [],
        "errors": [],
        "final_response": None,
        "messages": [],
    }
    assert state["query"] == "test"
    assert state["web_results"] == []


# ── Registry tests ────────────────────────────────────────────────────────────

def test_filter_relevant_empty_domain():
    from mcpclient.registry import LocalCapabilityRegistry
    reg = LocalCapabilityRegistry()
    # No tools loaded → returns empty list, no crash
    result = reg.filter_relevant("find python repos", domain="code", top_k=5)
    assert result == []


def test_registry_all_domains_not_loaded():
    from mcpclient.registry import LocalCapabilityRegistry
    reg = LocalCapabilityRegistry()
    assert not reg.all_domains_loaded()


# ── Supervisor routing test ───────────────────────────────────────────────────

def test_route_to_domains_single():
    from agent.supervisor import route_to_domains
    state: ResearchState = {
        "query": "test", "required_domains": ["web"],
        "web_results": [], "file_results": [], "data_results": [],
        "code_results": [], "errors": [], "final_response": None, "messages": [],
    }
    result = route_to_domains(state)
    assert result == "web_search"


def test_route_to_domains_parallel():
    from agent.supervisor import route_to_domains
    state: ResearchState = {
        "query": "test", "required_domains": ["web", "code"],
        "web_results": [], "file_results": [], "data_results": [],
        "code_results": [], "errors": [], "final_response": None, "messages": [],
    }
    result = route_to_domains(state)
    assert isinstance(result, list)
    assert "web_search" in result
    assert "code_search" in result


def test_route_no_domains():
    from agent.supervisor import route_to_domains
    state: ResearchState = {
        "query": "test", "required_domains": [],
        "web_results": [], "file_results": [], "data_results": [],
        "code_results": [], "errors": [], "final_response": None, "messages": [],
    }
    result = route_to_domains(state)
    assert result == "generate_response"
