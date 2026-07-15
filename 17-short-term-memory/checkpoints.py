"""Restore a LangGraph thread from SQLite."""

from langgraph.graph import StateGraph, MessagesState, START, END
from langgraph.checkpoint.sqlite import SqliteSaver
from tempfile import TemporaryDirectory
from pathlib import Path


def acknowledge(state):
    return {
        "messages": [("assistant", f"Received turn {len(state['messages']) // 2 + 1}")]
    }


builder = StateGraph(MessagesState)
builder.add_node("ack", acknowledge)
builder.add_edge(START, "ack")
builder.add_edge("ack", END)
with TemporaryDirectory() as folder:
    for thread, text in [
        ("migration", "Use snapshot 07"),
        ("other", "New task"),
        ("migration", "Restore plan"),
    ]:
        # Open a new connection for each turn.
        with SqliteSaver.from_conn_string(str(Path(folder) / "turns.db")) as state:
            graph = builder.compile(checkpointer=state)
            result = graph.invoke(
                {"messages": [("user", text)]}, {"configurable": {"thread_id": thread}}
            )
            print(thread, [m.content for m in result["messages"]])
