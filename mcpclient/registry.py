from __future__ import annotations

import asyncio
import logging
from typing import TYPE_CHECKING

import numpy as np
from sentence_transformers import SentenceTransformer

if TYPE_CHECKING:
    from mcpclient.client import MCPToolDefinition

logger = logging.getLogger(__name__)

_EMBEDDER = SentenceTransformer("all-MiniLM-L6-v2")

# Tools the planner should never select — they mislead it without helping the user.
# list_allowed_directories only returns the sandbox root, not its contents, so the
# LLM keeps picking it for "list my files" queries and then dead-ends.
_SUPPRESSED_TOOLS: dict[str, set[str]] = {
    "file": {"list_allowed_directories"},
    # brave_answers returns only Brave's curated direct-answer card, which is empty
    # for niche/technical terms — the planner keeps picking it for "give me details"
    # queries and then dead-ends. Force it onto brave_web_search instead.
    "web": {"brave_answers"},
}


class LocalCapabilityRegistry:
    def __init__(self) -> None:
        self._tools: dict[str, list[MCPToolDefinition]] = {}

    async def load(self, domain: str) -> None:
        from mcpclient.client import get_client

        logger.info("Loading capabilities for domain: %s", domain)
        try:
            async with asyncio.timeout(20):
                async with get_client(domain) as client:
                    tools = await client.list_tools()

            suppressed = _SUPPRESSED_TOOLS.get(domain, set())
            if suppressed:
                tools = [t for t in tools if t.name not in suppressed]

            for tool in tools:
                tool.embedding = _EMBEDDER.encode(
                    f"{tool.name}: {tool.description}",
                    normalize_embeddings=True,
                ).tolist()

            self._tools[domain] = tools
            logger.info("Loaded %d tools for domain '%s'", len(tools), domain)

        except Exception as exc:
            logger.warning("Failed to load tools for domain '%s': %s", domain, exc)
            self._tools[domain] = []

    def get_tools(self, domain: str) -> list[MCPToolDefinition]:
        return self._tools.get(domain, [])

    def filter_relevant(self, query: str, domain: str, top_k: int = 5) -> list[MCPToolDefinition]:
        tools = self._tools.get(domain, [])
        if not tools:
            return []

        query_vec = _EMBEDDER.encode(query, normalize_embeddings=True)
        scored = [
            (float(np.dot(query_vec, np.array(t.embedding))), t)
            for t in tools
            if t.embedding
        ]
        scored.sort(key=lambda x: x[0], reverse=True)
        selected = [t for _, t in scored[:top_k]]
        logger.debug("Tool RAG [%s]: '%s' → %s", domain, query[:60], [t.name for t in selected])
        return selected

    def all_domains_loaded(self) -> bool:
        return bool(self._tools)


# ── Singleton ─────────────────────────────────────────────────────────────────

_registry = LocalCapabilityRegistry()


async def initialize_registry(domains: list[str] | None = None) -> None:
    if domains is None:
        domains = ["web", "file", "data", "code"]
    for domain in domains:
        await _registry.load(domain)


def get_registry() -> LocalCapabilityRegistry:
    return _registry
