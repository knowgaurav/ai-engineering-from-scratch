"""Resolve server settings without exposing values."""

from discovery import RAW_MCP_CONFIG, resolve_mcp_configs
from pathlib import Path

for settings in [{}, {"GITHUB_TOKEN": "sample-value"}]:
    config, missing = resolve_mcp_configs(
        RAW_MCP_CONFIG, Path.cwd() / "sample_repo", settings
    )
    for name, server in config.items():
        enabled = all(server.get("env", {}).values())
        print(name, "ready" if enabled else "missing setting", server.get("command"))
    print("Unresolved keys", missing)
