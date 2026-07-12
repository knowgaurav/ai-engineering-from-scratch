"""Grade LangChain tool traces and resulting state."""

from langchain.tools import tool
from langchain.agents import create_agent
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "01-llms"))
from chat_model import chat, request


def evaluate(turns):
    ledger = {}

    @tool
    def close_ticket(ticket_id: str) -> str:
        """Set one ticket to closed."""
        ledger[ticket_id] = "closed"
        return "saved"

    agent = create_agent(chat(*turns), [close_ticket])
    state = agent.invoke({"messages": [("user", "Close T7")]})
    calls = [c for m in state["messages"] if m.type == "ai" for c in m.tool_calls]
    receipts = {
        m.tool_call_id
        for m in state["messages"]
        if m.type == "tool" and m.status == "success"
    }
    return {
        "claimed": state["messages"][-1].content,
        "tool_succeeded": any(c["id"] in receipts for c in calls),
        "correct_state": ledger == {"T7": "closed"},
    }


for turns in [
    ["Done"],
    [request("close_ticket", "a", ticket_id="T8"), "Done"],
    [request("close_ticket", "b", ticket_id="T7"), "Done"],
]:
    print(evaluate(turns))
