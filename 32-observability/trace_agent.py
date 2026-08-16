"""Trace LangChain model and tool events locally."""

import asyncio
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "01-llms"))
sys.path.insert(0, str(ROOT / "19-agents"))
from chat_model import chat, request
from tool_graph import locate
from langchain.agents import create_agent


async def trace():
    agent = create_agent(
        chat(request("locate", "lookup", symbol="PLAN_LIMIT"), "billing.py"),
        tools=[locate],
    )
    open_events = {}
    order = []
    async for event in agent.astream_events(
        {"messages": [("user", "Locate PLAN_LIMIT")]},
        config={"tags": ["billing"], "metadata": {"request_id": "lookup-7"}},
        version="v2",
    ):
        kind = event["event"]
        if not kind.startswith(("on_chat_model_", "on_tool_")):
            continue
        run = event["run_id"]
        if kind.endswith("_start"):
            open_events[run] = event["name"]
            order.append(kind)
        elif kind.endswith("_end"):
            name = open_events.pop(run)
            # Keep correlation IDs and component names. Omit raw request content.
            print(
                event["metadata"]["request_id"],
                name,
                run,
                "parent",
                event["parent_ids"][-1],
            )
    assert not open_events
    assert order == ["on_chat_model_start", "on_tool_start", "on_chat_model_start"]


if __name__ == "__main__":
    asyncio.run(trace())
