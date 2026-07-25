"""Resume a paused LangGraph action."""

from typing import TypedDict
from langgraph.graph import StateGraph, START, END
from langgraph.types import interrupt, Command
from langgraph.checkpoint.memory import InMemorySaver


class Request(TypedDict):
    amount: int
    status: str


def review(state):
    decision = interrupt({"reserve_usd": state["amount"]})
    return {"status": "approved" if decision == "approve" else "cancelled"}


builder = StateGraph(Request)
builder.add_node("review", review)
builder.add_edge(START, "review")
builder.add_edge("review", END)
app = builder.compile(checkpointer=InMemorySaver())
for i, decision in enumerate(["approve", "reject"]):
    config = {"configurable": {"thread_id": str(i)}}
    paused = app.invoke({"amount": 90, "status": "pending"}, config)
    print(paused["__interrupt__"][0].value)
    print(app.invoke(Command(resume=decision), config))
