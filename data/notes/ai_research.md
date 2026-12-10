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
