"""Render the compiled supervisor graph to an image / Mermaid text.

Usage (from project root, with the venv):

    PYTHONPATH="$PWD" ./.venv/bin/python generate_graph.py            # PNG via mermaid.ink (needs internet)
    PYTHONPATH="$PWD" ./.venv/bin/python generate_graph.py --local    # PNG via local Chromium (offline)
    PYTHONPATH="$PWD" ./.venv/bin/python generate_graph.py --mermaid   # print Mermaid text only
    PYTHONPATH="$PWD" ./.venv/bin/python generate_graph.py --xray      # expand domain subgraphs

The PNG is written to docs/supervisor-graph.png.
"""

from __future__ import annotations

import sys
from pathlib import Path

OUT = Path(__file__).parent / "docs" / "supervisor-graph.png"


def main() -> None:
    from agent.supervisor import SUPERVISOR

    # --xray expands each domain subgraph into its own nodes instead of a single box.
    xray = "--xray" in sys.argv
    graph = SUPERVISOR.get_graph(xray=xray)

    if "--mermaid" in sys.argv:
        print(graph.draw_mermaid())
        return

    if "--local" in sys.argv:
        # Offline: renders with a local headless Chromium (pip install pyppeteer).
        from langchain_core.runnables.graph import MermaidDrawMethod
        png = graph.draw_mermaid_png(draw_method=MermaidDrawMethod.PYPPETEER)
    else:
        # Default: POSTs the graph to https://mermaid.ink (needs internet).
        png = graph.draw_mermaid_png()

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_bytes(png)
    print(f"Wrote {OUT} ({len(png)} bytes)")


if __name__ == "__main__":
    main()
