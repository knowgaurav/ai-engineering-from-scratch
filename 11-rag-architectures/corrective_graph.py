"""Retry weak retrieval with LangGraph conditional edges."""

from typing import TypedDict
from langgraph.graph import StateGraph, START, END
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "06-rag"))
sys.path.insert(0, str(ROOT / "09-lexical-search"))
from retriever_agent import index
from lexical_retriever import lexical


class State(TypedDict):
    question: str
    files: list[str]
    route: str


lookup = lexical()
vectors = index()


def exact(s):
    return {
        "route": "exact",
        "files": [d.metadata["file"] for d in lookup.invoke(s["question"])],
    }


def semantic(s):
    hits = vectors.similarity_search_with_score(s["question"], k=1)
    # Illustrative cutoff. Calibrate on representative held-out queries.
    files = [doc.metadata["file"] for doc, score in hits if score >= 0.25]
    return {"route": "dense" if files else "abstain", "files": files}


graph = StateGraph(State)
graph.add_node("exact", exact)
graph.add_node("semantic", semantic)
graph.add_edge(START, "exact")
graph.add_conditional_edges("exact", lambda s: END if s["files"] else "semantic")
graph.add_edge("semantic", END)
app = graph.compile()
for q in ["PLAN_LIMIT", "reimbursements", "lunar geology"]:
    print(app.invoke({"question": q}))
