from __future__ import annotations

import asyncio
import concurrent.futures
import json
import os
import sqlite3
import threading
from dataclasses import dataclass, field
from typing import Any, Awaitable, Callable, Protocol, runtime_checkable

import httpx
from mcp import ClientSession
from mcp.client.streamable_http import streamable_http_client

_NOT_INIT = "Client not initialised — use as async context manager"


@dataclass
class MCPToolDefinition:
    name: str
    description: str
    input_schema: dict
    # populated by registry after load
    embedding: list[float] = field(default_factory=list)


@runtime_checkable
class ToolClient(Protocol):
    """
    Uniform async tool-client interface. Both real MCP servers (over HTTP) and
    in-process providers implement this, so the registry and domain subgraphs
    don't care how a domain is backed.
    """

    async def __aenter__(self) -> "ToolClient": ...
    async def __aexit__(self, *args: Any) -> None: ...
    async def list_tools(self) -> list[MCPToolDefinition]: ...
    async def call_tool(self, name: str, arguments: dict) -> list[Any]: ...


# ── Isolated event-loop worker ─────────────────────────────────────────────────

class _LoopWorker:
    """
    Runs a dedicated asyncio event loop on its own thread and drives the MCP
    session from a SINGLE long-lived task on that loop.

    Why a single task: anyio's streamable-http transport opens a structured
    task group when the session is entered. That group must be exited by the
    same task that entered it, or anyio raises 'Attempted to exit cancel scope
    in a different task'. Scheduling open/call/close as separate
    run_coroutine_threadsafe tasks (even on the same thread) still trips this.
    So we keep one serving task that owns the whole open → calls → close
    lifecycle, and feed it work through a queue.
    """

    def __init__(self) -> None:
        self._loop = asyncio.new_event_loop()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()
        self._queue: asyncio.Queue | None = None
        self._ready: concurrent.futures.Future | None = None

    def _run(self) -> None:
        asyncio.set_event_loop(self._loop)
        self._loop.run_forever()

    def start_session(self, opener: Callable[[], Any]) -> None:
        """
        Launch the serving task. `opener()` returns an async context manager that
        yields an initialized session. Blocks the calling thread until the session
        is open (or raises if opening failed).
        """
        self._ready = concurrent.futures.Future()
        asyncio.run_coroutine_threadsafe(self._serve(opener), self._loop)
        self._ready.result(timeout=30)  # propagate open errors to the caller

    async def _serve(self, opener: Callable[[], Any]) -> None:
        self._queue = asyncio.Queue()
        try:
            async with opener() as session:
                self._ready.set_result(True)
                while True:
                    item = await self._queue.get()
                    if item is None:  # close signal
                        self._queue.task_done()
                        break
                    coro_factory, result_future = item
                    try:
                        result = await coro_factory(session)
                        self._loop.call_soon_threadsafe(result_future.set_result, result)
                    except BaseException as exc:  # noqa: BLE001 — propagate to caller
                        self._loop.call_soon_threadsafe(result_future.set_exception, exc)
                    finally:
                        self._queue.task_done()
        except BaseException as exc:  # noqa: BLE001
            if not self._ready.done():
                self._ready.set_exception(exc)

    async def submit_call(self, coro_factory: Callable[[Any], Awaitable[Any]]) -> Any:
        """Run coro_factory(session) on the serving task; await result from any loop."""
        result_future: concurrent.futures.Future = concurrent.futures.Future()
        self._loop.call_soon_threadsafe(self._queue.put_nowait, (coro_factory, result_future))
        return await asyncio.wrap_future(result_future)

    async def close(self) -> None:
        if self._queue is not None:
            self._loop.call_soon_threadsafe(self._queue.put_nowait, None)
            await asyncio.sleep(0.05)  # let the serving task unwind the session
        self.shutdown()

    def shutdown(self) -> None:
        self._loop.call_soon_threadsafe(self._loop.stop)
        self._thread.join(timeout=10)
        if not self._loop.is_closed():
            self._loop.close()


# ── Real MCP server over HTTP (streamable-http transport) ──────────────────────

class HttpMCPClient:
    """
    Async context-manager wrapper around an MCP server reachable over HTTP.

    The HTTP transport + ClientSession are opened, used, and closed by one task
    on a dedicated worker thread (see _LoopWorker), so the anyio task group is
    entered and exited in the same task — avoiding the 'cancel scope in a
    different task' crash under uvicorn.
    """

    def __init__(self, url: str):
        self._url = url
        self._worker: _LoopWorker | None = None

    async def __aenter__(self) -> "HttpMCPClient":
        self._worker = _LoopWorker()

        def opener():
            return _McpSession(self._url)

        # start_session blocks only until the session is open (or errors).
        await asyncio.get_running_loop().run_in_executor(
            None, self._worker.start_session, opener
        )
        return self

    async def __aexit__(self, *args: Any) -> None:
        if self._worker is None:
            return
        try:
            await self._worker.close()
        finally:
            self._worker = None

    async def list_tools(self) -> list[MCPToolDefinition]:
        assert self._worker, _NOT_INIT

        async def _call(session):
            return await session.list_tools()

        result = await self._worker.submit_call(_call)
        return [
            MCPToolDefinition(
                name=t.name,
                description=t.description or "",
                input_schema=t.input_schema if isinstance(t.input_schema, dict) else {},
            )
            for t in result.tools
        ]

    async def call_tool(self, name: str, arguments: dict) -> list[Any]:
        assert self._worker, _NOT_INIT

        async def _call(session):
            return await session.call_tool(name, arguments)

        result = await self._worker.submit_call(_call)
        output: list[Any] = []
        for block in result.content:
            if hasattr(block, "text"):
                try:
                    output.append(json.loads(block.text))
                except (json.JSONDecodeError, TypeError):
                    output.append(block.text)
            else:
                output.append(str(block))
        return output


class _McpSession:
    """Async context manager that opens an MCP ClientSession over HTTP and yields
    the initialized session. Used entirely within one task on the worker loop."""

    def __init__(self, url: str):
        self._url = url
        self._transport_cm = None
        self._session: ClientSession | None = None

    async def __aenter__(self) -> ClientSession:
        self._transport_cm = streamable_http_client(self._url)
        read, write = await self._transport_cm.__aenter__()
        self._session = ClientSession(read, write)
        await self._session.__aenter__()
        await self._session.initialize()
        return self._session

    async def __aexit__(self, *args: Any) -> None:
        if self._session:
            await self._session.__aexit__(*args)
        if self._transport_cm:
            await self._transport_cm.__aexit__(*args)


# ── In-process provider: SQLite (data domain) ─────────────────────────────────

class SqliteToolClient:
    """
    In-process read-only SQLite tool provider. Mirrors the tool names of the
    (abandoned) mcp-server-sqlite so existing planner prompts keep working.
    """

    _TOOLS = [
        MCPToolDefinition(
            name="list_tables",
            description="List all table names in the SQLite database.",
            input_schema={"type": "object", "properties": {}, "additionalProperties": False},
        ),
        MCPToolDefinition(
            name="describe_table",
            description="Return the column schema for a given table.",
            input_schema={
                "type": "object",
                "properties": {"table_name": {"type": "string"}},
                "required": ["table_name"],
            },
        ),
        MCPToolDefinition(
            name="read_query",
            description="Run a read-only SELECT query and return the matching rows.",
            input_schema={
                "type": "object",
                "properties": {"query": {"type": "string"}},
                "required": ["query"],
            },
        ),
    ]

    def __init__(self, db_path: str):
        self._db_path = db_path

    async def __aenter__(self) -> "SqliteToolClient":
        return self

    async def __aexit__(self, *args: Any) -> None:
        return None

    async def list_tools(self) -> list[MCPToolDefinition]:
        return list(self._TOOLS)

    async def call_tool(self, name: str, arguments: dict) -> list[Any]:
        conn = sqlite3.connect(self._db_path)
        conn.row_factory = sqlite3.Row
        try:
            if name == "list_tables":
                rows = conn.execute(
                    "SELECT name FROM sqlite_master WHERE type='table' "
                    "AND name NOT LIKE 'sqlite_%'"
                ).fetchall()
                return [{"name": r["name"]} for r in rows]

            if name == "describe_table":
                table = str(arguments.get("table_name", ""))
                if not table.replace("_", "").isalnum():
                    raise ValueError(f"invalid table name: {table!r}")
                rows = conn.execute(f"PRAGMA table_info({table})").fetchall()
                return [dict(r) for r in rows]

            if name == "read_query":
                sql = str(arguments.get("query", "")).strip()
                if not sql.lower().lstrip("(").startswith("select"):
                    raise ValueError("read_query only accepts SELECT statements")
                rows = conn.execute(sql).fetchall()
                return [dict(r) for r in rows]

            raise ValueError(f"unknown sqlite tool: {name}")
        finally:
            conn.close()


# ── In-process provider: GitHub (code domain) ─────────────────────────────────

class GithubToolClient:
    """
    In-process GitHub provider backed by the public REST API (api.github.com).
    Works unauthenticated (low rate limit); a PAT raises the limit to 5000/hr.
    Tool names mirror the GitHub MCP server so planner prompts keep working.
    """

    _BASE = "https://api.github.com"

    _TOOLS = [
        MCPToolDefinition(
            name="search_repositories",
            description="Search public GitHub repositories by keyword/topic. Returns top matches.",
            input_schema={
                "type": "object",
                "properties": {
                    "query": {"type": "string"},
                    "per_page": {"type": "integer", "default": 5},
                },
                "required": ["query"],
            },
        ),
        MCPToolDefinition(
            name="get_file_contents",
            description="Fetch the contents of a file in a repository by owner/repo/path.",
            input_schema={
                "type": "object",
                "properties": {
                    "owner": {"type": "string"},
                    "repo": {"type": "string"},
                    "path": {"type": "string"},
                },
                "required": ["owner", "repo", "path"],
            },
        ),
    ]

    def __init__(self, token: str | None = None):
        headers = {"Accept": "application/vnd.github+json"}
        if token:
            headers["Authorization"] = f"Bearer {token}"
        self._headers = headers
        self._http: httpx.AsyncClient | None = None

    async def __aenter__(self) -> "GithubToolClient":
        self._http = httpx.AsyncClient(base_url=self._BASE, headers=self._headers, timeout=15.0)
        return self

    async def __aexit__(self, *args: Any) -> None:
        if self._http:
            await self._http.aclose()

    async def list_tools(self) -> list[MCPToolDefinition]:
        return list(self._TOOLS)

    async def call_tool(self, name: str, arguments: dict) -> list[Any]:
        assert self._http, _NOT_INIT

        if name == "search_repositories":
            per_page = int(arguments.get("per_page", 5))
            resp = await self._http.get(
                "/search/repositories",
                params={"q": arguments.get("query", ""), "per_page": per_page},
            )
            resp.raise_for_status()
            return [resp.json()]  # {"items": [...]} — code_agent.normalize handles this

        if name == "get_file_contents":
            owner = arguments.get("owner", "")
            repo = arguments.get("repo", "")
            path = arguments.get("path", "")
            resp = await self._http.get(f"/repos/{owner}/{repo}/contents/{path}")
            resp.raise_for_status()
            return [resp.json()]

        raise ValueError(f"unknown github tool: {name}")


# ── Domain → client factory ────────────────────────────────────────────────────

def _get_web_client() -> HttpMCPClient:
    url = os.environ.get("WEB_MCP_URL", "http://127.0.0.1:8080/mcp")
    return HttpMCPClient(url)


def _get_file_client() -> HttpMCPClient:
    url = os.environ.get("FILE_MCP_URL", "http://127.0.0.1:3001/mcp")
    return HttpMCPClient(url)


def _get_data_client() -> SqliteToolClient:
    db_path = os.path.abspath(os.environ.get("SQLITE_DB_PATH", "./data/research.db"))
    return SqliteToolClient(db_path)


def _get_code_client() -> GithubToolClient:
    return GithubToolClient(token=os.environ.get("GITHUB_PERSONAL_ACCESS_TOKEN"))


_FACTORIES = {
    "web":  _get_web_client,
    "file": _get_file_client,
    "data": _get_data_client,
    "code": _get_code_client,
}


def get_client(domain: str) -> ToolClient:
    factory = _FACTORIES.get(domain)
    if not factory:
        raise ValueError(f"Unknown tool domain: {domain}")
    return factory()
