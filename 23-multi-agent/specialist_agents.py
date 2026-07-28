"""Delegate to isolated LangChain agents as tools."""

from langchain.agents import create_agent
from langchain.tools import tool
from langchain.messages import AIMessage
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "01-llms"))
from chat_model import chat, request


def specialist(prompt, reply):
    return create_agent(chat(reply), system_prompt=prompt)


logs = specialist("Summarize the first error.", "09:09 database pool exhausted")
deployments = specialist(
    "Report the latest deployment time.", "09:12 checkout released"
)


@tool
def check_logs(service: str) -> str:
    """Ask the logs specialist for the first error."""
    return logs.invoke({"messages": [("user", service)]})["messages"][-1].content


@tool
def check_deploys(service: str) -> str:
    """Ask the release specialist for the deployment time."""
    return deployments.invoke({"messages": [("user", service)]})["messages"][-1].content


calls = [
    request(name, name, service="checkout").tool_calls[0]
    for name in ["check_logs", "check_deploys"]
]
coordinator = create_agent(
    chat(
        AIMessage(content="", tool_calls=calls), "The first error predates the release."
    ),
    [check_logs, check_deploys],
)
result = coordinator.invoke(
    {"messages": [("user", "Could the deployment explain the first checkout failure?")]}
)
for m in result["messages"]:
    if m.content:
        print(m.name or m.type, m.content)
assert {m.name for m in result["messages"] if m.type == "tool"} == {
    "check_logs",
    "check_deploys",
}
