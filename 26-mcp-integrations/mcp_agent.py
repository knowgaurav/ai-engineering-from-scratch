"""Run an asynchronous LangChain agent over MCP."""

import asyncio
from langchain.agents import create_agent
from langchain.agents.middleware import ToolCallLimitMiddleware
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from tempfile import TemporaryDirectory
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "01-llms"))
sys.path.insert(0, str(ROOT / "25-mcp"))
from chat_model import chat, request
from mcp_catalog import tools_for_search


async def run():
    tools = await tools_for_search()
    model = chat(
        request("find_symbol", "find", symbol="PLAN_LIMIT ="),
        "billing.py defines PLAN_LIMIT as 10.",
        live="--live" in sys.argv,
    )
    config = {"configurable": {"thread_id": "billing"}, "recursion_limit": 8}
    with TemporaryDirectory() as tmp:
        async with AsyncSqliteSaver.from_conn_string(tmp + "/chat.db") as saver:
            app = create_agent(
                model,
                tools,
                checkpointer=saver,
                middleware=[
                    ToolCallLimitMiddleware(
                        tool_name="find_symbol", run_limit=2, exit_behavior="end"
                    )
                ],
            )
            await app.ainvoke(
                {
                    "messages": [
                        ("user", "Find the definition of PLAN_LIMIT with find_symbol.")
                    ]
                },
                config,
            )
            messages = (await app.aget_state(config)).values["messages"]
            for message in messages:
                print(message.type, message.content)
            if "--live" not in sys.argv:
                assert any(
                    m.type == "tool" and "billing.py" in str(m.content)
                    for m in messages
                )


if __name__ == "__main__":
    asyncio.run(run())
