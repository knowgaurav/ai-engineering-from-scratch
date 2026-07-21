"""Restart a LangGraph workflow from SQLite."""

from typing import TypedDict
from pathlib import Path
from tempfile import TemporaryDirectory
from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.sqlite import SqliteSaver


class Build(TypedDict):
    project: str
    brief: str
    page: str


def plan(state):
    print("Preparing the brief")
    return {"brief": f"Seat limits for {state['project']}"}


def build(saver):
    graph = StateGraph(Build)
    graph.add_node("plan", plan)
    graph.add_node("render", lambda s: {"page": "# " + s["brief"]})
    graph.add_edge(START, "plan")
    graph.add_edge("plan", "render")
    graph.add_edge("render", END)
    # Pause at a known boundary to reproduce a restart without a crash.
    return graph.compile(checkpointer=saver, interrupt_before=["render"])


config = {"configurable": {"thread_id": "project-42"}}
with TemporaryDirectory() as folder:
    path = str(Path(folder) / "build.db")
    with SqliteSaver.from_conn_string(path) as db:
        app = build(db)
        app.invoke({"project": "Atlas"}, config)
        print("Pending", app.get_state(config).next)
    with SqliteSaver.from_conn_string(path) as db:
        app = build(db)
        assert app.get_state(config).next == ("render",)
        print("Resumed", app.invoke(None, config))
        assert not app.get_state(config).next
