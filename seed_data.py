"""
seed_data.py — run once before starting the server.

Creates:
  - ./data/research.db   with two tables (topics, resources)
  - ./data/notes/        with sample markdown notes

Usage:
    python seed_data.py
"""

import os
import sqlite3
import pathlib

DB_PATH    = "./data/research.db"
NOTES_DIR  = pathlib.Path("./data/notes")

# ── SQLite ────────────────────────────────────────────────────────────────────

def seed_database():
    os.makedirs("./data", exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    cur  = conn.cursor()

    cur.executescript("""
    CREATE TABLE IF NOT EXISTS topics (
        id          INTEGER PRIMARY KEY AUTOINCREMENT,
        name        TEXT NOT NULL,
        category    TEXT,
        priority    TEXT CHECK(priority IN ('high','medium','low')),
        notes       TEXT,
        created_at  TEXT DEFAULT (date('now'))
    );

    CREATE TABLE IF NOT EXISTS resources (
        id          INTEGER PRIMARY KEY AUTOINCREMENT,
        title       TEXT NOT NULL,
        url         TEXT,
        topic_id    INTEGER REFERENCES topics(id),
        type        TEXT CHECK(type IN ('article','video','paper','repo','book')),
        read_status TEXT CHECK(read_status IN ('unread','reading','done')) DEFAULT 'unread',
        rating      INTEGER CHECK(rating BETWEEN 1 AND 5),
        created_at  TEXT DEFAULT (date('now'))
    );
    """)

    cur.executemany(
        "INSERT OR IGNORE INTO topics (name, category, priority, notes) VALUES (?,?,?,?)",
        [
            ("LangGraph",         "AI Engineering",  "high",   "LangGraph stateful agent framework by LangChain"),
            ("RAG",               "AI Engineering",  "high",   "Retrieval-Augmented Generation patterns"),
            ("MCP Protocol",      "AI Engineering",  "high",   "Model Context Protocol for agent-tool integration"),
            ("FastAPI",           "Backend",         "medium", "Async Python web framework"),
            ("Vector Databases",  "AI Engineering",  "medium", "FAISS, Chroma, Qdrant, pgvector"),
            ("Prompt Engineering","AI Engineering",  "high",   "CoT, few-shot, structured output"),
            ("asyncio",           "Python",          "medium", "Python async concurrency patterns"),
            ("LLM Evals",         "AI Engineering",  "high",   "DeepEval, G-Eval, deterministic asserts"),
        ],
    )

    cur.executemany(
        "INSERT OR IGNORE INTO resources (title, url, topic_id, type, read_status, rating) VALUES (?,?,?,?,?,?)",
        [
            ("LangGraph Docs",             "https://langchain-ai.github.io/langgraph/", 1, "article", "done",    5),
            ("LangGraph How-to Guides",    "https://langchain-ai.github.io/langgraph/how-tos/", 1, "article", "reading", 4),
            ("RAG from Scratch",           "https://github.com/langchain-ai/rag-from-scratch", 2, "repo", "done", 5),
            ("Anthropic Contextual RAG",   "https://www.anthropic.com/news/contextual-retrieval", 2, "article", "done", 5),
            ("MCP Specification",          "https://modelcontextprotocol.io/specification", 3, "article", "reading", 4),
            ("FastAPI Docs",               "https://fastapi.tiangolo.com", 4, "article", "done", 5),
            ("Chroma Docs",                "https://docs.trychroma.com", 5, "article", "unread", None),
            ("Prompt Engineering Guide",   "https://www.promptingguide.ai", 6, "article", "done", 4),
            ("asyncio walkthrough",        "https://realpython.com/async-io-python/", 7, "article", "done", 4),
            ("DeepEval Docs",              "https://docs.confident-ai.com", 8, "article", "reading", 4),
        ],
    )

    conn.commit()
    conn.close()
    print(f"✓ Database seeded at {DB_PATH}")


# ── Local notes ───────────────────────────────────────────────────────────────

NOTES = {
    "ai_research.md": """\
# AI Research Notes

## LangGraph
- StateGraph + TypedDict state is the core pattern
- Use `Annotated[list, operator.add]` for reducer on parallel nodes
- `MemorySaver` is dev-only — use `PostgresSaver` in production
- Compile subgraphs ONCE at module level, never inside a node
- `interrupt()` re-runs the whole node on resume — keep side effects after it

## RAG Patterns
- Hierarchical chunking: small chunks embedded, parent chunk returned to LLM
- Contextual retrieval: prepend breadcrumb before embedding (Anthropic technique)
- Hybrid search = BM25 + dense vector + RRF (k=60)
- Cross-encoder reranking after bi-encoder retrieval
- Always pre-filter inside the vector DB, never post-filter

## MCP Protocol
- JSON-RPC 2.0 wire format (not REST)
- Three primitives: Tools, Resources, Prompts
- Tool bloat problem: 120 tools → 55% accuracy
- Fix: Tool RAG — semantic filtering to top-k tools before LLM sees them
""",

    "python_tips.md": """\
# Python Tips for AI Engineering

## Async gotchas
- `time.sleep()` blocks the event loop — always use `await asyncio.sleep()`
- `async def` without `await` returns a coroutine object — body never runs
- `asyncio.gather` returns in INPUT ORDER, not completion order
- Use `asyncio.gather(return_exceptions=True)` for partial failure handling
- CPU-bound work: `loop.run_in_executor(None, fn)` to avoid blocking

## Pydantic
- Validates STRUCTURE, not business logic — `12.0` might mean 1200%
- Use `model.model_dump()` not `dict(model)` in Pydantic v2
- `with_structured_output(schema)` forces LLM to output valid JSON

## FastAPI
- Use `lifespan` context manager for startup/shutdown (not `@on_event`)
- `StreamingResponse` with async generator for SSE token streaming
- Dependency injection with `Depends()` for auth context propagation

## Money
- Always use `Decimal`, never `float`, for financial calculations
- `float` has binary rounding errors: 0.1 + 0.2 != 0.3
""",

    "project_ideas.md": """\
# Project Ideas

## AI Projects

### 1. Document Q&A Agent
- Use LangGraph + RAG to answer questions over local PDFs
- Hierarchical chunking + contextual retrieval
- SQLite for metadata, ChromaDB for vectors
- Status: idea

### 2. GitHub Code Reviewer Agent
- Automatically review PRs using LangGraph + GitHub MCP
- LLM-as-judge for code quality
- Post review comments via GitHub API
- Status: planning

### 3. Personal Research Assistant (THIS PROJECT)
- Multi-domain search: web + files + DB + GitHub
- Hierarchical multi-agent with MCP servers
- Status: in progress

### 4. Local LLM Fine-tuning Pipeline
- Fine-tune Llama on domain-specific data
- LoRA for efficient training
- Evaluate with DeepEval
- Status: idea
""",
}


def seed_notes():
    NOTES_DIR.mkdir(parents=True, exist_ok=True)
    for filename, content in NOTES.items():
        path = NOTES_DIR / filename
        path.write_text(content)
        print(f"✓ Note created: {path}")


# ── Main ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("Seeding local data...\n")
    seed_database()
    seed_notes()
    print("\nDone. You can now run: uvicorn main:app --reload")
