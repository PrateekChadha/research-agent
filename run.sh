#!/usr/bin/env bash
# Start the two HTTP MCP servers (file + web) and the FastAPI app together.
# data + code domains are in-process and need nothing extra.
#
# Usage: ./run.sh
# Stop:  Ctrl-C (all child processes are cleaned up).

set -euo pipefail
cd "$(dirname "$0")"

# Load .env so BRAVE_API_KEY / NOTES_DIR etc. are available to the servers.
if [ -f .env ]; then
  set -a; . ./.env; set +a
fi

NOTES_DIR="${NOTES_DIR:-./data/notes}"
REGISTRY="https://registry.npmjs.org/"

pids=()
cleanup() {
  echo
  echo "Shutting down..."
  for pid in "${pids[@]:-}"; do
    kill "$pid" 2>/dev/null || true
  done
}
trap cleanup EXIT INT TERM

echo "Starting filesystem MCP (HTTP) on 127.0.0.1:3001 → $NOTES_DIR"
npx --registry "$REGISTRY" -y \
  @modelcontextprotocol/server-filesystem --transport streamable-http "$NOTES_DIR" &
pids+=($!)

if [ -n "${BRAVE_API_KEY:-}" ]; then
  echo "Starting Brave search MCP (HTTP) on 127.0.0.1:8080"
  npx --registry "$REGISTRY" -y \
    @brave/brave-search-mcp-server --transport http --host 127.0.0.1 --port 8080 &
  pids+=($!)
else
  echo "BRAVE_API_KEY not set — skipping web MCP server (web domain will load 0 tools)."
fi

# Give the MCP servers a moment to bind their ports before the app loads tools.
sleep 3

echo "Starting FastAPI app on http://127.0.0.1:8000"
.venv/bin/uvicorn main:app --host 127.0.0.1 --port 8000
