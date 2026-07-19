"""Model conditional transitions with LangGraph."""

from typing import TypedDict
from langgraph.graph import StateGraph, START, END
from agent_loop import search_codebase


class State(TypedDict):
    queries: list[str]
    hits: list[str]


def search(state):
    current, *remaining = state["queries"]
    return {"hits": search_codebase(current), "queries": remaining}


def route(state):
    return END if state["hits"] or not state["queries"] else "search"


builder = StateGraph(State)
builder.add_node("search", search)
builder.add_edge(START, "search")
builder.add_conditional_edges("search", route)
app = builder.compile()
for step in app.stream(
    {"queries": ["missing_limit", "PLAN_LIMIT", "unused"], "hits": []}
):
    print(step)
