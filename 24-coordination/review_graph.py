"""Join parallel LangGraph workers with Send."""

from typing import TypedDict, Annotated
from operator import add
from pathlib import Path
import ast
from langgraph.types import Send
from langgraph.graph import StateGraph, START, END


class Review(TypedDict):
    files: list[str]
    findings: Annotated[list, add]
    summary: dict


def dispatch(state):
    return [Send("inspect", {"file": f}) for f in state["files"]]


def inspect_file(job):
    path = Path(job["file"])
    tree = ast.parse(path.read_text())
    functions = sum(isinstance(n, ast.FunctionDef) for n in ast.walk(tree))
    return {"findings": [(path.name, functions)]}


def join(state):
    findings = state["findings"]
    assert len(findings) == len(state["files"])
    return {"summary": dict(sorted(findings))}


builder = StateGraph(Review)
builder.add_conditional_edges(START, dispatch, ["inspect"])
builder.add_node("inspect", inspect_file)
builder.add_node("join", join)
builder.add_edge("inspect", "join")
builder.add_edge("join", END)
repo = Path(__file__).resolve().parents[1] / "sample_repo"
result = builder.compile().invoke(
    {"files": [str(p) for p in repo.glob("*.py")]}, {"max_concurrency": 2}
)
print("Function counts", result["summary"])
