"""Separate retrieval and answer failures in LangGraph."""

from typing import TypedDict
from langgraph.graph import StateGraph, START, END
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "09-lexical-search"))
from lexical_retriever import lexical


class Row(TypedDict):
    query: str
    answer: int
    evidence: list[str]
    outcome: str


retriever = lexical()


def fetch(row):
    return {"evidence": [d.page_content for d in retriever.invoke(row["query"])]}


def check(row):
    # Narrow evidence check for a single literal assignment, not a general RAG judge.
    supported = any(
        f"PLAN_LIMIT = {row['answer']}" in doc.splitlines() for doc in row["evidence"]
    )
    return {"outcome": "supported" if supported else "unsupported answer"}


graph = StateGraph(Row)
graph.add_node("retrieve", fetch)
graph.add_node("verify", check)
graph.add_node("miss", lambda row: {"outcome": "missing evidence"})
graph.add_edge(START, "retrieve")
graph.add_conditional_edges(
    "retrieve",
    lambda row: (
        "verify" if any("PLAN_LIMIT =" in d for d in row["evidence"]) else "miss"
    ),
)
for node in ("verify", "miss"):
    graph.add_edge(node, END)
app = graph.compile()
for q, value in [("PLAN_LIMIT", 10), ("PLAN_LIMIT", 14), ("UNKNOWN_SYMBOL", 10)]:
    print(q, value, app.invoke({"query": q, "answer": value})["outcome"])
