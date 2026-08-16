"""Stop stalled LangGraph workers before recursion limits."""

from typing import TypedDict
from langgraph.graph import START, END, StateGraph
from langgraph.errors import GraphRecursionError
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "09-lexical-search"))
from lexical_retriever import lexical


class Search(TypedDict):
    query: str
    previous: list[str]
    stalled: bool
    found: bool


retriever = lexical()


def step(state):
    query = state["query"]
    if query in state["previous"]:
        return {"stalled": True}
    hits = retriever.invoke(query)
    return {"previous": [*state["previous"], query], "found": bool(hits)}


def route(state):
    if state["found"] or state["stalled"]:
        return END
    return "search"


def build(guard):
    graph = StateGraph(Search)
    graph.add_node("search", step)
    graph.add_edge(START, "search")
    if guard:
        graph.add_conditional_edges("search", route)
    else:
        graph.add_edge("search", "search")
    return graph.compile()


for guard, query in [
    (True, "PLAN_LIMIT"),
    (True, "UNKNOWN_KEY"),
    (False, "UNKNOWN_KEY"),
]:
    try:
        state = build(guard).invoke(
            {"query": query, "previous": [], "stalled": False, "found": False},
            {"recursion_limit": 4},
        )
        print(query, "ask for clarification" if state["stalled"] else "found")
    except GraphRecursionError:
        print("Fallback limit reached. Inspect the missing exit condition.")
