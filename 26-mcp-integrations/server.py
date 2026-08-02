"""Real local FastMCP stdio server exposing read-only tools scoped to sample_repo/.

Run client.py to launch this server as a subprocess over stdio.
Logs go strictly to stderr so stdout carries only MCP JSON-RPC frames.
"""

from __future__ import annotations

import logging
from pathlib import Path
import sys

from mcp.server.fastmcp import FastMCP

logging.basicConfig(stream=sys.stderr, level=logging.WARNING, format="[mcp-server] %(message)s")

REPO_ROOT = (Path(__file__).resolve().parent.parent / "sample_repo").resolve()
app = FastMCP("sample-repo-reader")


def _safe_path(filename: str) -> Path:
    """Resolve filename strictly inside REPO_ROOT, blocking traversal and escapes."""
    candidate = (REPO_ROOT / filename).resolve()
    if candidate == REPO_ROOT or REPO_ROOT not in candidate.parents:
        raise ValueError(f"Path escapes approved root: {filename}")
    if not candidate.is_file():
        raise ValueError(f"File not found in sample_repo/: {filename}")
    return candidate


@app.tool()
def list_repo_files() -> list[str]:
    """List Python source files inside the approved sample_repo/ directory."""
    return sorted(str(p.relative_to(REPO_ROOT)) for p in REPO_ROOT.glob("*.py"))


@app.tool()
def read_repo_file(filename: str, max_lines: int = 25) -> str:
    """Read up to max_lines from an approved file inside sample_repo/."""
    target = _safe_path(filename)
    lines = target.read_text(encoding="utf-8").splitlines()
    bounded = lines[: max(1, min(max_lines, 100))]
    return "\n".join(f"{i + 1}: {line}" for i, line in enumerate(bounded))


@app.tool()
def find_symbol(symbol: str) -> str:
    """Search sample_repo/ for an exact symbol substring and return file:line matches."""
    if not symbol.strip():
        raise ValueError("Symbol must be non-empty")
    hits: list[str] = []
    for path in sorted(REPO_ROOT.glob("*.py")):
        for lineno, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
            if symbol in line:
                hits.append(f"{path.name}:{lineno}: {line.strip()}")
    if not hits:
        raise ValueError(f"Symbol not found in sample_repo/: {symbol}")
    return "\n".join(hits)


if __name__ == "__main__":
    app.run(transport="stdio")
