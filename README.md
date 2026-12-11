# Research Agent

A local hierarchical **multi-agent** research assistant built on **LangGraph**, with
**human-in-the-loop (HITL)** plan approval and a **ReAct** file agent. It talks to tools over
**HTTP** — real MCP servers (filesystem, Brave) over the streamable-HTTP transport, plus
lightweight in-process providers (SQLite, GitHub). No stdio subprocesses in the request path,
so it runs cleanly locally and deploys cheaply.

---

## Architecture

```
User Query
    │
    ▼
FastAPI (main.py)  ──────────────┐
    │                            │  GET /          → web UI
    ▼                            │  POST /research → start, returns a plan to approve
Supervisor (LangGraph parent graph)   POST /research/{id}/resume → approve/edit/reject
  understand_query     ← LLM routes the query to the needed domains
    │
  plan_domains         ← web / data / code plan their tool calls (NO execution yet)
    │                    (file is excluded — it runs autonomously, see below)
    │
  await_approval  ◀──── interrupt() ─── human approves / edits / rejects the plan (HITL)
    │
  route_to_domains  (conditional fan-out to all required domains, in parallel)
    │              │              │              │
    ▼              ▼              ▼              ▼
WebAgent       FileAgent      DataAgent      CodeAgent
plan→validate  ReAct loop     plan→validate  plan→validate
→execute→norm  (create_agent) →execute→norm  →execute→norm
(Brave HTTP)   (FS HTTP)      (SQLite,        (GitHub REST,
                              in-process)     in-process)
    │              │              │              │
    └──────────────┴─── aggregate (add reducers) ┘
                              │
                              ▼
                       generate_response  → final synthesized answer
```

The diagram below is the **actual compiled LangGraph** (rendered from
`SUPERVISOR.get_graph()`). Dotted edges are the conditional fan-out from `await_approval`.

```mermaid
graph TD;
	__start__([__start__]):::first
	understand_query(understand_query)
	plan_domains(plan_domains)
	await_approval(await_approval)
	web_search(web_search)
	file_search(file_search)
	data_search(data_search)
	code_search(code_search)
	generate_response(generate_response)
	__end__([__end__]):::last
	__start__ --> understand_query;
	understand_query --> plan_domains;
	plan_domains --> await_approval;
	await_approval -.-> web_search;
	await_approval -.-> file_search;
	await_approval -.-> data_search;
	await_approval -.-> code_search;
	await_approval -.-> generate_response;
	web_search --> generate_response;
	file_search --> generate_response;
	data_search --> generate_response;
	code_search --> generate_response;
	generate_response --> __end__;
	classDef first fill-opacity:0
	classDef last fill:#bfb6fc
```

> Regenerate this with `PYTHONPATH="$PWD" ./.venv/bin/python generate_graph.py --mermaid`,
> or export a PNG with `generate_graph.py` (see the script header for offline/online options).

<details>
<summary><b>Expanded view</b> — each domain subgraph drilled open (<code>get_graph(xray=True)</code>)</summary>

The web / data / code domains each run a 4-node **plan → validate → execute → normalize**
pipeline. The file domain is a single <code>react</code> node — its tool-calling loop happens
*inside* the ReAct agent, not as graph nodes.

```mermaid
graph TD;
	__start__([__start__]):::first
	understand_query(understand_query)
	plan_domains(plan_domains)
	await_approval(await_approval)
	generate_response(generate_response)
	__end__([__end__]):::last
	__start__ --> understand_query;
	understand_query --> plan_domains;
	plan_domains --> await_approval;
	await_approval -.-> web_plan;
	await_approval -.-> data_plan;
	await_approval -.-> code_plan;
	await_approval -.-> file_react;
	await_approval -.-> generate_response;
	web_normalize --> generate_response;
	data_normalize --> generate_response;
	code_normalize --> generate_response;
	file_react --> generate_response;
	generate_response --> __end__;
	subgraph web_search
	web_plan(plan) --> web_validate(validate) --> web_execute(execute) --> web_normalize(normalize)
	end
	subgraph data_search
	data_plan(plan) --> data_validate(validate) --> data_execute(execute) --> data_normalize(normalize)
	end
	subgraph code_search
	code_plan(plan) --> code_validate(validate) --> code_execute(execute) --> code_normalize(normalize)
	end
	subgraph file_search
	file_react(react)
	end
	classDef first fill-opacity:0
	classDef last fill:#bfb6fc
```

Regenerate with `generate_graph.py --xray --mermaid`.

</details>

**Two agent shapes, one supervisor:**

- **Static plan-execute (web / data / code).** Each follows a 4-node subgraph:
  **Plan → Validate → Execute → Normalize**. Before execution, the supervisor runs only the
  **Plan → Validate** half, collects the proposed tool calls, and pauses at `await_approval`
  via LangGraph `interrupt()`. The human approves, edits the tool arguments, or rejects.
  Approved plans are injected back as `preset_plan`, so no re-planning happens after approval.

- **ReAct loop (file).** The file agent is a LangGraph **ReAct** agent
  (`langchain.agents.create_agent`) that chooses each tool call based on the *previous* tool's
  result — so it can **list a directory, then read the files it discovered, then answer**. A
  static plan can't do this (it can't feed one tool's output into the next tool's arguments).
  Because its action sequence isn't knowable up front, the file agent runs **autonomously**
  (no HITL gate) with a 5-iteration cap (`recursion_limit`).

The Capability Registry loads tool definitions at startup and uses **Tool RAG** (embedding
similarity) to filter the most relevant tools before the LLM sees them.

### LangGraph capabilities used

| Capability | Primitive | Where |
|-----------|-----------|-------|
| **Hierarchical graphs** | `StateGraph` parent + compiled subgraphs per domain | `supervisor.py`, `agent/subgraphs/*` |
| **Human-in-the-loop** | `interrupt()` pause + `Command(resume=…)` to continue | `supervisor.py` `await_approval_node`, `main.py` `/resume` |
| **Durable pause/resume** | `MemorySaver` checkpointer keyed by a per-run `thread_id` | `supervisor.py` `build_supervisor()` |
| **Parallel fan-out** | `add_conditional_edges` returning a *list* of node names | `supervisor.py` `route_to_domains` |
| **Safe concurrent writes** | `Annotated[list, operator.add]` + `add_messages` reducers | `agent/state.py` |
| **ReAct agent** | `create_agent(model, tools, system_prompt)` with tool-call looping | `agent/subgraphs/file_agent.py` |
| **Loop bounding** | `recursion_limit` (= 2·N+1 for N iterations) + `GraphRecursionError` | `file_agent.py` |
| **Conditional short-circuit** | route straight to `generate_response` on *reject* / no domains | `supervisor.py` `route_to_domains` |

---

## Screenshots

> Drop PNGs into `docs/screenshots/` to populate these.

### 1. File agent — ReAct find-then-read

The file domain lists the notes directory, reads the candidate files, and finds content
*inside* a file that filename matching alone would miss (e.g. a `## RAG Patterns` section in
`ai_research.md`).

<img width="1022" height="632" alt="image" src="https://github.com/user-attachments/assets/7e90555f-5778-4c21-82d1-5c139fa14a41" />


### 2. Human-in-the-loop plan approval

Before any web / data / code tool runs, the proposed per-domain plan is shown with
**Approve / Edit / Reject** — backed by LangGraph `interrupt()`.

<img width="1007" height="573" alt="image" src="https://github.com/user-attachments/assets/6328fe5c-c3fe-4a08-82f1-e9f5fd3e3937" />

<img width="982" height="886" alt="image" src="https://github.com/user-attachments/assets/0c4b532a-f58d-4148-a196-7931cf1121ef" />



### 3. Multi-domain parallel fan-out

A query spanning several domains fans out to parallel agents; the answer aggregates and cites
multiple sources (reducers merge concurrent writes safely).

<img width="917" height="747" alt="image" src="https://github.com/user-attachments/assets/af3a1872-eaad-4eb5-beb3-b00735ac58a2" />


---

## Tools / domains

| Domain | Backing | Transport | API Key | What it does |
|--------|---------|-----------|---------|-------------|
| `web`  | `@brave/brave-search-mcp-server` | **HTTP MCP** | Brave (free) | Real-time web search |
| `file` | `@modelcontextprotocol/server-filesystem` | **HTTP MCP** | None | Read/write local notes |
| `data` | stdlib `sqlite3` | **in-process** | None | Query local SQLite DB |
| `code` | GitHub REST (`api.github.com`) | **in-process** | GitHub PAT (optional) | Search repos & code |

> `data` and `code` are in-process because the old `mcp-server-sqlite` is abandoned
> (stdio-only) and GitHub's HTTP MCP is cloud-OAuth-only. They expose the same tool names
> as their MCP equivalents, so planner prompts are unchanged. `code` works without a token
> (low rate limit); a PAT raises it to 5000/hr.

---

## Setup

### 1. Prerequisites

```bash
python3 --version   # 3.12 recommended (3.14 has mcp/pydantic issues)
node --version      # 18+ (for the npx HTTP MCP servers: file + web)
```

No Docker required.

### 2. Install

```bash
cd research-agent
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

### 3. Get API keys

- **OpenAI** (required): `OPENAI_API_KEY`
- **Brave Search** (optional, for `web`): https://brave.com/search/api → `BRAVE_API_KEY`
- **GitHub PAT** (optional, raises `code` rate limit): https://github.com/settings/tokens → `GITHUB_PERSONAL_ACCESS_TOKEN`

### 4. Configure environment

```bash
cp .env.example .env
# Fill in OPENAI_API_KEY (and optionally BRAVE_API_KEY / GITHUB_PERSONAL_ACCESS_TOKEN).
# FILE_MCP_URL / WEB_MCP_URL default to the local HTTP servers started below.
```

### 5. Seed local data

```bash
python seed_data.py
```

Creates `./data/research.db` and `./data/notes/*.md`.

### 6. Run everything

The `data` and `code` domains are in-process and need nothing extra. The `file` and `web`
domains are **real MCP servers over HTTP** — start them in separate terminals (or use
`./run.sh`, which starts all three):

```bash
# Terminal 1 — filesystem MCP over HTTP (serves ./data/notes on 127.0.0.1:3001/mcp)
npx --registry https://registry.npmjs.org/ -y \
  @modelcontextprotocol/server-filesystem --transport streamable-http ./data/notes

# Terminal 2 — Brave search MCP over HTTP (127.0.0.1:8080/mcp); needs BRAVE_API_KEY
npx --registry https://registry.npmjs.org/ -y \
  @brave/brave-search-mcp-server --transport http --host 127.0.0.1 --port 8080

# Terminal 3 — the app
uvicorn main:app --port 8000
```

Or just:

```bash
./run.sh
```

If a HTTP MCP server isn't running, that domain simply loads 0 tools — the app still starts
and the other domains work.

---

## Usage

### Web UI (recommended)

Open **http://localhost:8000/** — type a query, review the proposed per-domain tool plan,
then **Approve**, **Apply edits & run**, or **Reject**.

### HITL flow via curl

```bash
# 1. Start a run — returns a thread_id + the plan awaiting approval
curl -s -X POST http://localhost:8000/research \
  -H "Content-Type: application/json" \
  -d '{"query": "Show me all topics in my research database"}'
# → {"status":"awaiting_approval","thread_id":"abc123","domains":["data"],"plans":{...}}

# 2a. Approve and get the answer
curl -s -X POST http://localhost:8000/research/abc123/resume \
  -H "Content-Type: application/json" \
  -d '{"action": "approve"}'

# 2b. Or reject (nothing executes)
curl -s -X POST http://localhost:8000/research/abc123/resume \
  -H "Content-Type: application/json" \
  -d '{"action": "reject"}'

# 2c. Or edit the tool arguments before running
curl -s -X POST http://localhost:8000/research/abc123/resume \
  -H "Content-Type: application/json" \
  -d '{"action": "edit", "plans": {"data": {"selected_tools":["read_query"],"tool_arguments":{"read_query":{"query":"SELECT name FROM topics WHERE priority=\"high\""}},"execution_order":[["read_query"]]}}}'
```

### Swagger UI

http://localhost:8000/docs

### Inspect loaded tools

```bash
curl http://localhost:8000/domains | python3 -m json.tool
```

---

## Example Response

```json
{
  "query": "What notes do I have about RAG patterns?",
  "response": "Your local notes cover the following RAG patterns:\n- Hierarchical chunking: small chunks embedded, parent returned to LLM\n- Contextual retrieval: prepend breadcrumb before embedding\n- Hybrid search: BM25 + dense vector + RRF (k=60)\n- Cross-encoder reranking\n- Always pre-filter inside the vector DB\n\nSource: ./data/notes/ai_research.md",
  "domains_used": ["file"],
  "source_counts": {"web": 0, "file": 1, "data": 0, "code": 0},
  "errors": []
}
```

---

## Run Tests

```bash
pytest tests/test_agents.py -v
```

---

## How it maps to the Procurement Agent

| Procurement Agent | This Project |
|------------------|-------------|
| ProcSearchAgent (supervisor) | ResearchAgent supervisor |
| SupplierAgent | WebAgent (Brave MCP) |
| ContractAgent | FileAgent (Filesystem MCP) |
| InvoiceAgent | DataAgent (SQLite MCP) |
| CatalogAgent | CodeAgent (GitHub MCP) |
| Supplier MCP Server (~40 tools) | Brave Search MCP (~2 tools) |
| Contract MCP Server (~40 tools) | Filesystem MCP (~11 tools) |
| PostgreSQL checkpointer | In-memory (add `PostgresSaver` to extend) |
| JWT auth + tenant isolation | Not included (local dev) |
| Redis capability registry | In-memory `LocalCapabilityRegistry` |

Every core pattern is identical:
- Supervisor routes to domain agents (parallel where possible)
- Static domains (web/data/code): discover tools → plan → validate → execute → normalize
- The file domain is a **ReAct agent** that chains tool calls (find-then-read)
- Tool RAG filters relevant tools before LLM planning
- `Annotated[list, operator.add]` reducers handle parallel writes
- Partial failure: one domain failing doesn't block the others

---

## Extending the Project

### Add PostgreSQL checkpointing (conversation memory)

```python
# In main.py lifespan:
from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver

async with AsyncPostgresSaver.from_conn_string(DATABASE_URL) as saver:
    await saver.setup()
    app.state.supervisor = build_supervisor(checkpointer=saver)
```

### Add a new domain (e.g. Slack, Notion, Jira)

1. Add a client factory in `mcpclient/client.py` (HTTP MCP or in-process) and register it
   in `_FACTORIES`
2. Add a new subgraph in `agent/subgraphs/`:
   - For a **plan-approve** domain: reuse the plan/validate/execute/normalize shape and
     expose a `PLAN_ONLY_SUBGRAPH`, then register it in `_PLAN_ONLY` in `supervisor.py`.
   - For an **autonomous ReAct** domain (like `file`): build a single `react_node` with
     `create_agent` and leave it out of `_PLAN_ONLY` so it skips the HITL gate.
3. Add a result model + `*AgentState` in `agent/state.py`
4. Register the runner (and plan-only subgraph, if plan-approve) in `agent/supervisor.py`
5. Add the domain to `initialize_registry()` in `main.py`'s lifespan

The supervisor automatically picks it up once `required_domains` can include the new domain name.
