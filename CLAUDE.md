# CLAUDE.md

Guidance for working in this repository. Read this first.

## Project overview

`research-agent` is a hierarchical multi-agent research assistant. A LangGraph
**supervisor** routes a natural-language query to one or more **domain subgraphs**
(`web`, `file`, `data`, `code`), each of which plans → validates → executes MCP-style
tool calls → normalizes results. A final node synthesizes an answer from all domains.

It is designed as a clickable portfolio piece: a FastAPI backend + a minimal single-page
web UI, with a **human-in-the-loop (HITL) plan-approval** step before any tool runs.

## ⚠️ The big gotcha: anyio cancel-scope crash from `streamable_http_client`

**This is the single most important thing to understand before touching
`mcpclient/client.py`.**

Symptom:

```
RuntimeError: Attempted to exit cancel scope in a different task than it was entered in
```

### What it is

anyio's structured concurrency requires that a task group (a "cancel scope") be
**entered and exited by the same asyncio task**. The MCP transports — both the old
stdio transport AND the `streamable_http_client` HTTP transport — open such a task group
inside their async context manager. Under uvicorn's event-loop/task topology, the
context-manager teardown ran on a *different* task than the one that opened it, so anyio
raised the error at close time.

### Why it was surprising

The original migration assumed "switch stdio → HTTP and the crash disappears." **That was
wrong.** The bug is transport-independent — it is about *which task* enters/exits the
anyio task group, not about stdio vs HTTP. After the HTTP switch, the **same cancel-scope
crash reappeared, now originating from `streamable_http_client`** at session teardown
(the handshake succeeded; it crashed on `__aexit__`).

### The fix (do not undo this)

`mcpclient/client.py` isolates the **entire MCP session lifecycle — open → all calls →
close — on ONE long-lived task** running on a dedicated thread with its own event loop.
See `_LoopWorker`:

- `_LoopWorker` spins up `asyncio.new_event_loop()` on a daemon thread.
- A single `_serve(opener)` task does `async with opener() as session:` and then loops,
  pulling work off an `asyncio.Queue`. Because the `async with` is entered and exited by
  this one task, anyio is satisfied.
- Callers submit work via `submit_call(coro_factory)`, which puts `(coro_factory, future)`
  on the queue (`call_soon_threadsafe`) and awaits the result through
  `asyncio.wrap_future` bridging a `concurrent.futures.Future`.
- Close is a sentinel `None` on the queue so the serving task unwinds the session itself.

Naive approaches that **do not** work and were already tried:
- Per-call `run_coroutine_threadsafe` of open/call/close as separate tasks — still crashes
  (different tasks).
- Just moving to a thread without the single-serving-task queue — still crashes.

If you ever "simplify" `HttpMCPClient` back to a plain `async with streamable_http_client(...)`
in the request path, the crash will return under uvicorn. Keep the `_LoopWorker`.

## Architecture

```
POST /research
      │
understand_query      ← LLM picks required domains (web/file/data/code)
      │
plan_domains          ← runs each domain's PLAN_ONLY subgraph (plan+validate, NO tool calls)
      │
await_approval        ← interrupt(): returns {query, domains, per-domain plans} to the API
      │   resume payload: {"action":"approve"|"edit"|"reject", "plans"?: {...}}
      ├─ reject  → generate_response ("cancelled by the user")
      └─ approve → fan out (parallel) to web_search / file_search / data_search / code_search
                        │   (approved plan injected as preset_plan → plan_node skips the LLM)
                 generate_response → END
```

- `agent/supervisor.py` — the graph above. Compiled with `MemorySaver` because
  `interrupt()` needs a checkpointer. Each `/research` call uses a uuid `thread_id` so the
  interrupt can be resumed.
- `agent/subgraphs/{web,file,data,code}_agent.py` — each is a `plan → validate → execute →
  normalize` graph, plus a `PLAN_ONLY_SUBGRAPH` (`plan → validate`) reused by the
  supervisor's planning stage. If `state["preset_plan"]` is set, `plan_node` returns it
  directly and skips the planner LLM (single source of truth after approval).
- `agent/state.py` — `ResearchState` (adds `domain_plans`, `approval`); per-domain states
  add optional `preset_plan`.
- `mcpclient/client.py` — the uniform `ToolClient` protocol + the four backends.
- `mcpclient/registry.py` — loads each domain's tools and does tool-RAG
  (`filter_relevant`, SentenceTransformer `all-MiniLM-L6-v2`).
- `main.py` — FastAPI app; `static/index.html` — the UI.

## Hybrid tool strategy

| Domain | Backend | Transport | Notes |
|--------|---------|-----------|-------|
| `web`  | Brave Search MCP server | real HTTP MCP (`streamable_http_client`) | `WEB_MCP_URL`, needs `BRAVE_API_KEY` |
| `file` | filesystem MCP server   | real HTTP MCP (`streamable_http_client`) | `FILE_MCP_URL` |
| `data` | SQLite (`SqliteToolClient`) | **in-process** Python (stdlib `sqlite3`) | sqlite's MCP server is abandoned/stdio-only |
| `code` | GitHub (`GithubToolClient`) | **in-process** Python (`httpx` → api.github.com) | github's HTTP MCP is cloud-OAuth-only; works tokenless |

All four implement the same `ToolClient` protocol (`list_tools` / `call_tool` →
`list[Any]`), so the registry and subgraphs don't care how a domain is backed. In-process
providers avoid subprocesses in the request path entirely.

## Other gotchas

- **mcp 2.3.0 field name:** `Tool.input_schema` (snake_case), NOT `inputSchema`. Using the
  camelCase name raises `'Tool' object has no attribute 'inputSchema'`.
- **langchain-openai 1.x structured output:** strict `json_schema` mode requires
  `additionalProperties: false`, which is incompatible with `DomainSearchPlan`'s open
  `dict[str, dict]` fields (`tool_arguments`). All four subgraph planners therefore use
  `.with_structured_output(DomainSearchPlan, method="function_calling")`. Do not drop the
  `method="function_calling"` — it will throw an OpenAI 400 "`additionalProperties`
  required to be false".
- **Destructive SQL** is blocked in `data_agent.validate_node` (DROP/TRUNCATE/DELETE/ALTER)
  and `SqliteToolClient.read_query` only accepts SELECT.

## Running locally

Use the project venv: **`.venv` (Python 3.12.16)**.

```bash
./run.sh
```

`run.sh` loads `.env`, starts the filesystem MCP server (and Brave if `BRAVE_API_KEY` is
set), waits, then launches uvicorn. It traps cleanup to kill child servers on exit.

Manual equivalent:

```bash
# filesystem MCP (file domain) — Node, over HTTP
npx --registry https://registry.npmjs.org/ -y @modelcontextprotocol/server-filesystem \
    --transport streamable-http "$NOTES_DIR"   # default 127.0.0.1:3001, endpoint /mcp

# brave MCP (web domain) — optional, needs BRAVE_API_KEY
npx --registry https://registry.npmjs.org/ -y @brave/brave-search-mcp-server \
    --transport http --host 127.0.0.1 --port 8080   # endpoint /mcp

.venv/bin/uvicorn main:app --port 8000
```

If an MCP server URL is unreachable, that domain simply loads 0 tools (handled gracefully
in `registry.load`). `data` and `code` need no servers — they are in-process.

Then open http://127.0.0.1:8000/ for the UI, or hit the API:

```bash
# 1) start a run — returns awaiting_approval + thread_id + per-domain plans
curl -s localhost:8000/research -H 'content-type: application/json' \
  -d '{"query":"Show me all topics in my research database"}'

# 2) approve (use the thread_id from step 1)
curl -s localhost:8000/research/<thread_id>/resume -H 'content-type: application/json' \
  -d '{"action":"approve"}'
```

Resume actions: `approve`, `reject`, or `edit` (with a `plans` body overriding
`tool_arguments`).

## Env vars

- `OPENAI_API_KEY` — required (planning + synthesis LLMs).
- `FILE_MCP_URL` (default `http://127.0.0.1:3001/mcp`), `NOTES_DIR` — file domain.
- `WEB_MCP_URL` (default `http://127.0.0.1:8080/mcp`), `BRAVE_API_KEY` — web domain.
- `SQLITE_DB_PATH` (default `./data/research.db`) — data domain.
- `GITHUB_PERSONAL_ACCESS_TOKEN` — optional, raises GitHub rate limit 10 → 5000/hr.

See `.env.example`.

## Tests

```bash
.venv/bin/pytest tests/test_agents.py -v
```

Tests mock MCP, so the transport swap shouldn't break them.

## Planned work (not yet implemented)

### Multi-turn conversational `/research` (reuse `thread_id` as a conversation id)

**Goal:** let a client reuse a `thread_id` across turns so a follow-up ("get data from
that table") is answered using the previous turn's history. User-driven follow-ups — NOT
an autonomous inner loop. Each turn stays a clean `plan → approve → execute → answer`
cycle; the conversation ends when the user stops asking. Explicitly NOT doing: a ReAct /
self-looping `data` agent, and NOT overloading the `interrupt`/`Command(resume=...)`
channel — new turns are fresh `ainvoke`s on the same `thread_id` (design "A"), resume
stays approval-only.

**What already exists (scaffolding, currently dead):**
- `thread_id`-keyed checkpointing — `_config` (`main.py`), `MemorySaver` (`supervisor.py`).
- `messages` channel on `ResearchState` — `Annotated[list, add_messages]` (`state.py`),
  seeded at `main.py`. **But no node reads or writes it yet** — `understand_query` and
  `generate_response` only touch `state["query"]`, so history never accumulates.

**What's missing / the work:**
1. **API (`main.py`):** add optional `thread_id` to `ResearchRequest`; reuse it instead of
   always minting a uuid. Guard a reused thread with `SUPERVISOR.aget_state` — if it's
   parked at the approval interrupt, return 409 ("resolve the pending approval first")
   rather than silently discarding the plan. On the reuse path do NOT re-seed
   `messages: []` (that wipes history — `add_messages` must accumulate).
2. **Write `messages` at turn boundaries (`supervisor.py`):** `understand_query_node`
   appends a `HumanMessage(query)`; `generate_response_node` appends an
   `AIMessage(response)`. Each completed turn then leaves a (human, ai) pair in the
   checkpoint.
3. **Thread history into routing + `data` planning:** user *text* history is not enough —
   the planner needs prior *results* too (e.g. the table name that came back). Pass a
   compact history slice into `understand_query`'s router prompt and into
   `plan_domains_node`'s `PLAN_ONLY` subgraph invocation (currently just
   `{"query": ...}`). Add a `history` field to `DataAgentState` and update
   `data_agent.plan_node`'s prompt to resolve references like "that/above table" against
   it. Scope to the `data` domain only for this pass.
4. **Response (`main.py`):** add `thread_id` to `ResearchResponse` so the client has it on
   the *final* response (today only `ApprovalResponse` carries it) to send the next turn.
5. **(Durability, optional) `MemorySaver` → `SqliteSaver`:** `MemorySaver` keeps history
   only while the server runs on one worker. Swap to `SqliteSaver` for durability across
   restarts / multiple workers. Same change needed for the multi-worker and AWS items
   below — keep it a separate step so the conversation change and the infra change don't
   mix.

**Risks to verify:** `add_messages` must accumulate not reset (don't pass `messages: []`
on reuse); parked-thread 409 handling or the run desyncs; trim history to a recent slice
in the planner prompt to avoid token bloat (prompt-size trim, NOT a conversation cap).

**Suggested order:** steps 1+2+4 (working multi-turn loop where history accumulates) →
step 3 (makes "that table" actually resolve) → step 5 (durability, if wanted).

## AWS (future, out of scope now)

Containerize uvicorn + the two Node MCP servers (or run the MCP servers as separate tasks),
and swap `MemorySaver` → a persistent checkpointer so interrupts survive across instances.
