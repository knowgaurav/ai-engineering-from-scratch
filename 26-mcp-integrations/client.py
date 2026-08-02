"""Real MCP SDK client launching server.py over stdio with protocol trace and an integration map."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
import sys

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

# Offline map of external MCP integrations (no accounts needed).
MCP_INTEGRATIONS = [
    {
        "name": "github",
        "server": "npx -y @modelcontextprotocol/server-github",
        "transport": "stdio",
        "scope": "Fine-grained ${GITHUB_TOKEN} in .env scoped to selected repos",
    },
    {
        "name": "filesystem",
        "server": "npx -y @modelcontextprotocol/server-filesystem ${CWD}",
        "transport": "stdio",
        "scope": "Runtime ${CWD} root only; no parent-dir escapes",
    },
    {
        "name": "playwright",
        "server": "npx @playwright/mcp@latest",
        "transport": "stdio",
        "scope": "Pair with ModelCallLimitMiddleware(15) + ToolCallLimitMiddleware(5) to stop search loops",
    },
    {
        "name": "local-fastmcp",
        "server": "python 26-mcp-integrations/server.py",
        "transport": "stdio",
        "scope": "Read-only FastMCP tools pinned to sample_repo/ (stderr logging only)",
    },
]


async def run_mcp_session() -> None:
    server = Path(__file__).with_name("server.py").resolve()
    params = StdioServerParameters(command=sys.executable, args=[str(server)])

    # MCP client calls are async (requiring async build_agent / ainvoke in the host).
    async with stdio_client(params) as (reader, writer):
        async with ClientSession(reader, writer) as session:
            print("-> REQ initialize")
            init = await session.initialize()
            print(
                f"<- RES initialize: server={init.serverInfo.name} "
                f"protocol={init.protocolVersion} tools_cap={bool(init.capabilities.tools)}"
            )

            print("-> REQ tools/list")
            catalog = await session.list_tools()
            print(f"<- RES tools/list: {len(catalog.tools)} tools")
            for tool in catalog.tools:
                req = tool.inputSchema.get("required", [])
                print(f"   - {tool.name}(required={req}): {tool.description}")

            # 1. Read-only discovery inside approved root
            print("\n-> REQ tools/call list_repo_files {}")
            files_res = await session.call_tool("list_repo_files", {})
            assert not files_res.isError
            print(f"<- RES isError={files_res.isError}: {[c.text for c in files_res.content]}")

            # 2. Exact symbol lookup across sample_repo/
            args = {"symbol": "AuditEventType.PERMISSION_DENIED"}
            print(f"-> REQ tools/call find_symbol {json.dumps(args)}")
            sym_res = await session.call_tool("find_symbol", args)
            assert not sym_res.isError
            print(f"<- RES isError={sym_res.isError}:")
            for line in sym_res.content[0].text.splitlines():
                print("  ", line)

            # 3. Scoped file read (succeeds)
            read_args = {"filename": "audit.py", "max_lines": 8}
            print(f"-> REQ tools/call read_repo_file {json.dumps(read_args)}")
            ok_res = await session.call_tool("read_repo_file", read_args)
            assert not ok_res.isError
            print(f"<- RES isError={ok_res.isError}: {len(ok_res.content[0].text.splitlines())} lines")

            # 4. Failure cases: path traversal & unknown symbol checked via result.isError
            for label, tool_name, bad_args in [
                ("path traversal", "read_repo_file", {"filename": "../README.md"}),
                ("missing symbol", "find_symbol", {"symbol": "NONEXISTENT_TOKEN_42"}),
            ]:
                print(f"-> REQ tools/call {tool_name} {json.dumps(bad_args)}")
                bad_res = await session.call_tool(tool_name, bad_args)
                print(f"<- RES [{label}] isError={bad_res.isError}: {bad_res.content[0].text}")


def main() -> None:
    asyncio.run(run_mcp_session())
    print("\nExternal MCP integration map (offline reference):")
    for item in MCP_INTEGRATIONS:
        print(f"  - {item['name']} ({item['transport']}): {item['server']} | {item['scope']}")


if __name__ == "__main__":
    main()
