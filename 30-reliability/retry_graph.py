"""Retry transient LangGraph node failures selectively."""

from typing import TypedDict
from langgraph.graph import START, END, StateGraph
from langgraph.types import RetryPolicy


class Query(TypedDict):
    symbol: str
    answer: int


def lookup(state):
    attempts.append(state["symbol"])
    if state["symbol"] != "PLAN_LIMIT":
        raise ValueError("Unknown symbol")
    if len(attempts) < 3:
        raise TimeoutError("Temporary index delay")
    return {"answer": 10}


builder = StateGraph(Query)
builder.add_node(
    "lookup",
    lookup,
    retry_policy=RetryPolicy(
        retry_on=TimeoutError, max_attempts=3, initial_interval=0.01, jitter=False
    ),
)
builder.add_edge(START, "lookup")
builder.add_edge("lookup", END)
graph = builder.compile()
for symbol in ["PLAN_LIMIT", "UNKNOWN"]:
    attempts = []
    try:
        print(graph.invoke({"symbol": symbol}))
    except ValueError as exc:
        print(exc)
    print("Attempts", len(attempts))
    assert len(attempts) == (3 if symbol == "PLAN_LIMIT" else 1)
