"""Discover and filter LangChain MCP tools."""

from pathlib import Path
import asyncio, sys
from langchain_mcp_adapters.client import MultiServerMCPClient


def reader():
    server = Path(__file__).resolve().parents[1] / "26-mcp-integrations" / "server.py"
    return MultiServerMCPClient(
        {
            "repo": {
                "transport": "stdio",
                "command": sys.executable,
                "args": ["-B", str(server)],
            }
        }
    )


async def tools_for_search():
    tools = await reader().get_tools()
    # Limit the model-facing catalog to one operation. Enforce paths at the server too.
    return [tool for tool in tools if tool.name == "find_symbol"]


async def main():
    tools = await tools_for_search()
    assert len(tools) == 1
    tool = tools[0]
    print(tool.name, tool.args)
    print(await tool.ainvoke({"symbol": "class BillingService"}))


if __name__ == "__main__":
    asyncio.run(main())
