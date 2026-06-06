"""Validate LangChain agent output with ToolStrategy."""

from langchain.agents import create_agent
from langchain.agents.structured_output import ToolStrategy
from itinerary import Trip
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "01-llms"))
from chat_model import chat, request

draft = dict(
    destination="Pune",
    duration=2,
    budget="low",
    daily_plan=[dict(day=1, activities=["Museum"])],
)
fixed = {
    **draft,
    "daily_plan": [*draft["daily_plan"], dict(day=2, activities=["Park"])],
}
agent = create_agent(
    chat(
        request("Trip", "draft", **draft),
        request("Trip", "repair", **fixed),
        live="--live" in sys.argv,
    ),
    response_format=ToolStrategy(Trip),
)
result = agent.invoke(
    {"messages": [("user", "Two days in Pune on a low budget.")]},
    {"recursion_limit": 8},
)
for msg in result["messages"]:
    if msg.type == "tool":
        print(msg.tool_call_id, msg.content[:150])
print(result["structured_response"].model_dump_json())
assert (
    result["structured_response"].duration
    == len(result["structured_response"].daily_plan)
    == 2
)
