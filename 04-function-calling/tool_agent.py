"""Run a LangChain agent with a typed weather tool."""

from langchain.agents import create_agent
from langchain.tools import tool
from weather_tool import weather
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "01-llms"))
from chat_model import chat, request


@tool
def observation(city: str) -> dict:
    """Look up the local weather observation for one city."""
    return weather(city)


print(observation.args)
model = chat(
    request("observation", "weather-1", city="Pune"),
    "Rain, 23 C in Pune.",
    live="--live" in sys.argv,
)
agent = create_agent(
    model,
    [observation],
    system_prompt="Always check the observation before answering. Never guess.",
)
state = agent.invoke(
    {"messages": [("user", "What is the weather in Pune?")]}, {"recursion_limit": 8}
)
for message in state["messages"]:
    message.pretty_print()
