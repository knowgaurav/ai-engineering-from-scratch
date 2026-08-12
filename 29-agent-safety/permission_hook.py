"""Authorize LangChain tool calls with runtime context."""

from dataclasses import dataclass
from langchain.tools import tool
from langchain.agents import create_agent
from langchain.agents.middleware import wrap_tool_call
from langchain.messages import ToolMessage
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "01-llms"))
from chat_model import chat, request


@dataclass(frozen=True)
class Access:
    role: str


@wrap_tool_call
def authorize(call, handler):
    # The host provides the role. Model-generated arguments cannot grant it.
    if call.tool_call["name"] == "save_label" and call.runtime.context.role != "editor":
        return ToolMessage(
            content="Read-only role", status="error", tool_call_id=call.tool_call["id"]
        )
    return handler(call)


def run(role):
    labels = []

    @tool
    def save_label(label: str) -> str:
        """Append a label to a temporary list."""
        labels.append(label)
        return "saved"

    agent = create_agent(
        chat(request("save_label", "tag", label="billing"), "Finished"),
        [save_label],
        middleware=[authorize],
        context_schema=Access,
    )
    result = agent.invoke(
        {"messages": [("user", "Mark as billing")]}, context=Access(role)
    )
    print(role, result["messages"][-2].content, labels)
    assert len(labels) == int(role == "editor")


for role in ["reviewer", "editor"]:
    run(role)
