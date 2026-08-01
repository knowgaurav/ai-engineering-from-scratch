"""Host-side MCP config resolution, JSON-RPC 2.0 trace, 1:1 discovery and policy routing.

Models an MCP host (MultiServerMCPClient + JSON config
with ${VAR} and runtime ${CWD} substitution + JSON-RPC 2.0 protocol lifecycle)
completely offline without external accounts or API tokens.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import re

RAW_MCP_CONFIG = {
    "mcp_servers": {
        "github": {
            "command": "npx",
            "args": ["-y", "@modelcontextprotocol/server-github"],
            "env": {"GITHUB_PERSONAL_ACCESS_TOKEN": "${GITHUB_TOKEN}"},
            "transport": "stdio",
        },
        "filesystem": {
            "command": "npx",
            "args": ["-y", "@modelcontextprotocol/server-filesystem", "${CWD}"],
            "transport": "stdio",
        },
        "playwright": {
            "command": "npx",
            "args": ["@playwright/mcp@latest"],
            "transport": "stdio",
            "limits": {"model_calls": 15, "tool_calls": 5},
        },
        "docs": {
            "url": "https://docs.internal.example/mcp",
            "transport": "streamable_http",
        },
    }
}

# Synthetic tools/list snapshots returned by each 1:1 client session.
SIMULATED_DISCOVERY = {
    "github": {
        "status": "connected",
        "tools": [
            {"name": "search_code", "description": "Search code across repositories"},
            {"name": "get_file_contents", "description": "Read a file from a repo"},
            {"name": "push_files", "description": "Commit and push files to a branch"},
        ],
    },
    "filesystem": {
        "status": "connected",
        "tools": [
            {"name": "read_file", "description": "Read a file inside allowed root"},
            {"name": "list_directory", "description": "List entries inside allowed root"},
            {"name": "delete_file", "description": "Delete a file inside allowed root"},
        ],
    },
    "docs": {
        "status": "connected",
        "tools": [
            {"name": "search_code", "description": "Search internal engineering docs"},
        ],
    },
    "playwright": {
        "status": "disconnected",
        "tools": [
            {"name": "browser_navigate", "description": "Open a URL in isolated browser"},
        ],
    },
}


def resolve_mcp_configs(raw_config: dict, cwd: Path, env: dict[str, str] | None = None) -> tuple[dict, list[str]]:
    """Expand ${VAR} placeholders from env and inject runtime ${CWD} safely."""
    lookup = dict(env if env is not None else os.environ)
    lookup["CWD"] = str(cwd)
    missing: list[str] = []

    def _replace(match: re.Match[str]) -> str:
        var = match.group(1)
        val = lookup.get(var, "")
        if not val:
            missing.append(var)
        return val

    def expand(value):
        if isinstance(value, dict):
            return {k: expand(v) for k, v in value.items()}
        if isinstance(value, list):
            return [expand(v) for v in value]
        if isinstance(value, str):
            return re.sub(r"\$\{(\w+)\}", _replace, value)
        return value

    return expand(raw_config["mcp_servers"]), sorted(set(missing))


def discover(server_sessions: dict, allowed_tools: set[str]) -> tuple[dict[str, tuple[str, str]], list[str]]:
    """Build a collision-free host routing table from connected 1:1 client sessions."""
    routes: dict[str, tuple[str, str]] = {}
    skipped: list[str] = []
    for server, payload in server_sessions.items():
        if payload.get("status") != "connected":
            skipped.append(f"{server} ({payload.get('status', 'unknown')})")
            continue
        for tool in payload["tools"]:
            local_name = f"{server}.{tool['name']}"
            if local_name not in allowed_tools:
                skipped.append(f"{local_name} (denied by policy)")
                continue
            if local_name in routes:
                raise ValueError(f"Conflicting tool definition: {local_name}")
            routes[local_name] = (server, tool["name"])
    return routes, skipped


def route(routes: dict[str, tuple[str, str]], local_name: str, args: dict, req_id: int = 3) -> tuple[str, dict]:
    """Translate a namespaced host tool call into a JSON-RPC 2.0 tools/call frame."""
    if local_name not in routes:
        raise PermissionError(f"Tool unavailable or unauthorized: {local_name}")
    server, remote_name = routes[local_name]
    frame = {
        "jsonrpc": "2.0",
        "id": req_id,
        "method": "tools/call",
        "params": {"name": remote_name, "arguments": args},
    }
    return server, frame


def trace_protocol_lifecycle() -> None:
    """Print the JSON-RPC 2.0 request/response lifecycle for one 1:1 MCP session."""
    exchanges = [
        (
            "initialize",
            {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2025-03-26", "clientInfo": {"name": "code-harness", "version": "1.0"}}},
            {"jsonrpc": "2.0", "id": 1, "result": {"protocolVersion": "2025-03-26", "capabilities": {"tools": {}}, "serverInfo": {"name": "filesystem-mcp"}}},
        ),
        (
            "tools/list",
            {"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}},
            {"jsonrpc": "2.0", "id": 2, "result": {"tools": [{"name": "read_file", "inputSchema": {"type": "object", "required": ["path"]}}]}},
        ),
        (
            "tools/call (ok)",
            {"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {"name": "read_file", "arguments": {"path": "audit.py"}}},
            {"jsonrpc": "2.0", "id": 3, "result": {"isError": False, "content": [{"type": "text", "text": "class AuditEventType(Enum): ..."}]}},
        ),
        (
            "tools/call (domain error)",
            {"jsonrpc": "2.0", "id": 4, "method": "tools/call", "params": {"name": "read_file", "arguments": {"path": "../README.md"}}},
            {"jsonrpc": "2.0", "id": 4, "result": {"isError": True, "content": [{"type": "text", "text": "Path escapes allowed root"}]}},
        ),
    ]
    print("JSON-RPC 2.0 protocol trace (1:1 client <-> server):")
    for stage, req, resp in exchanges:
        print(f"  [{stage}] -> {json.dumps(req)}")
        print(f"  [{stage}] <- {json.dumps(resp)}")


def main() -> None:
    trace_protocol_lifecycle()

    sample_cwd = (Path(__file__).resolve().parent.parent / "sample_repo").resolve()
    configs, missing = resolve_mcp_configs(RAW_MCP_CONFIG, cwd=sample_cwd, env={})
    print("\nResolved MCP servers:")
    for name, cfg in configs.items():
        target = cfg.get("url") or f"{cfg['command']} {' '.join(cfg['args'])}"
        print(f"  - {name} [{cfg['transport']}]: {target}")
    print("Unset secret placeholders (kept out of JSON):", missing)

    # Read-only allowlist: both github.search_code and docs.search_code coexist cleanly.
    allowed = {"github.search_code", "docs.search_code", "filesystem.read_file"}
    routes, skipped = discover(SIMULATED_DISCOVERY, allowed)
    print("\nAuthorized host routes (collision-free):")
    for idx, local_name in enumerate(sorted(routes), start=10):
        server, frame = route(routes, local_name, {"query": "AuditEventType"}, req_id=idx)
        print(f"  {local_name} -> server={server} method={frame['method']} remote={frame['params']['name']}")

    print("\nFiltered out (disconnected or denied):", skipped)
    for blocked in ("github.push_files", "filesystem.delete_file", "playwright.browser_navigate"):
        try:
            route(routes, blocked, {})
        except PermissionError as err:
            print(f"  BLOCKED {blocked}: {err}")


if __name__ == "__main__":
    main()
