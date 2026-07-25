"""Edit or reject LangChain tools before execution."""

from langchain.agents import create_agent
from langchain.agents.middleware import HumanInTheLoopMiddleware
from langchain.tools import tool
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "01-llms"))
from chat_model import chat, request


def review(decision):
    drafts = []

    @tool
    def save_draft(title: str) -> str:
        """Add a short title to the in-memory draft queue."""
        if not 1 <= len(title.strip()) <= 60:
            raise ValueError("Invalid title")
        drafts.append(title)
        return "saved"

    gate = HumanInTheLoopMiddleware(
        interrupt_on={
            "save_draft": {"allowed_decisions": ["approve", "edit", "reject"]}
        }
    )
    agent = create_agent(
        chat(request("save_draft", "d1", title="Draft"), "Review complete"),
        [save_draft],
        middleware=[gate],
        checkpointer=InMemorySaver(),
    )
    config = {"configurable": {"thread_id": "draft-" + decision["type"]}}
    paused = agent.invoke({"messages": [("user", "Prepare the billing draft")]}, config)
    print("Pending", paused["__interrupt__"][0].value["action_requests"])
    assert not drafts
    agent.invoke(Command(resume={"decisions": [decision]}), config)
    print(decision["type"], drafts)
    return drafts


for decision, expected in [
    ({"type": "approve"}, ["Draft"]),
    (
        {
            "type": "edit",
            "edited_action": {"name": "save_draft", "args": {"title": "Billing"}},
        },
        ["Billing"],
    ),
    ({"type": "reject", "message": "Missing source"}, []),
]:
    actual = review(decision)
    assert actual == expected
