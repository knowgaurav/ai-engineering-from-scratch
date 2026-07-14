"""Trim LangChain history with before_model."""

from langchain.agents import create_agent, AgentState
from langchain.agents.middleware import before_model
from langchain.messages import RemoveMessage
from langgraph.graph.message import REMOVE_ALL_MESSAGES
from langgraph.runtime import Runtime
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "01-llms"))
from chat_model import chat, request
from langchain.messages import ToolMessage


@before_model
def last_turns(state: AgentState, runtime: Runtime):
    # Cut at a user boundary so a tool result never loses its call.
    messages = state["messages"]
    starts = [i for i, m in enumerate(messages) if m.type == "human"]
    if len(starts) > 2:
        keep = messages[starts[-2] :]
        return {"messages": [RemoveMessage(id=REMOVE_ALL_MESSAGES), *keep]}


history = [
    ("user", "Old ticket"),
    ("assistant", "Closed"),
    ("user", "Seat limit?"),
    request("lookup", "limit"),
    ToolMessage(content="10", tool_call_id="limit"),
    ("assistant", "Ten seats"),
    ("user", "Would 11 fit?"),
]
agent = create_agent(chat("No, eleven exceeds ten."), middleware=[last_turns])
messages = agent.invoke({"messages": history})["messages"]
print([(m.type, m.content) for m in messages])
assert [m.type for m in messages] == ["human", "ai", "tool", "ai", "human", "ai"]
