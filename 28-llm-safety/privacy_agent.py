"""Redact LangChain inputs and outputs with PIIMiddleware."""

from langchain.agents import create_agent
from langchain.agents.middleware import PIIMiddleware
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "01-llms"))
from chat_model import chat

# Two different synthetic addresses exercise both sides of the boundary.
guard = PIIMiddleware(
    "email", strategy="redact", apply_to_input=True, apply_to_output=True
)
agent = create_agent(chat("Contact support@example.org."), middleware=[guard])
state = agent.invoke({"messages": [("user", "Reply to buyer@example.org")]})
for m in state["messages"]:
    print(m.type, m.content)
    assert "@example.org" not in m.content
