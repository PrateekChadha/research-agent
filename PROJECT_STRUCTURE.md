research-agent/
├── .env.example          # copy to .env and fill in keys
├── requirements.txt
├── main.py               # FastAPI entry point  →  POST /research
├── seed_data.py          # one-time script to populate SQLite + local notes
│
├── agent/
│   ├── __init__.py
│   ├── state.py          # ResearchState TypedDict + all Pydantic result models
│   ├── supervisor.py     # parent LangGraph: understand → route → aggregate → respond
│   └── subgraphs/
│       ├── __init__.py
│       ├── web_agent.py      # Brave Search MCP  subgraph
│       ├── file_agent.py     # Filesystem MCP    subgraph
│       ├── data_agent.py     # SQLite MCP        subgraph
│       └── code_agent.py     # GitHub MCP        subgraph
│
├── mcp/
│   ├── __init__.py
│   ├── client.py         # MCPClient wrapper + per-server factory functions
│   └── registry.py       # LocalCapabilityRegistry (in-memory + Tool RAG filtering)
│
├── data/
│   ├── notes/            # local text files the filesystem agent reads/writes
│   │   ├── ai_research.md
│   │   ├── python_tips.md
│   │   └── project_ideas.md
│   └── research.db       # SQLite — created by seed_data.py
│
└── tests/
    └── test_agents.py    # basic smoke tests
