"""Call MCP tools through the LangChain adapter."""

from langchain_mcp_adapters.client import MultiServerMCPClient
import asyncio, sys
from pathlib import Path


async def run():
    config = {
        "repo": {
            "transport": "stdio",
            "command": sys.executable,
            "args": ["-B", str(Path(__file__).with_name("server.py").resolve())],
        }
    }
    client = MultiServerMCPClient(config)
    tools = {tool.name: tool for tool in await client.get_tools()}
    print("Available", sorted(tools))
    result = await tools["find_symbol"].ainvoke({"symbol": "class BillingService"})
    print(result)
    assert "billing.py" in str(result)


if __name__ == "__main__":
    asyncio.run(run())
