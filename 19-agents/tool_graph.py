"""Compare create_agent with an explicit LangGraph tool loop."""

from langchain.agents import create_agent
from langchain.tools import tool
from langgraph.graph import MessagesState, StateGraph, START
from langgraph.prebuilt import ToolNode, tools_condition
from agent_loop import search_codebase
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "01-llms"))
from chat_model import chat, request


@tool
def locate(symbol: str) -> list[str]:
    """Find files containing an exact identifier in the example project."""
    return search_codebase(symbol)


def build_graph(model):
    bound = model.bind_tools([locate])

    def think(state):
        return {"messages": [bound.invoke(state["messages"])]}

    graph = StateGraph(MessagesState)
    graph.add_node("model", think)
    graph.add_node("tools", ToolNode([locate]))
    graph.add_edge(START, "model")
    graph.add_conditional_edges("model", tools_condition)
    graph.add_edge("tools", "model")
    return graph.compile()


def build_agent(model):
    return create_agent(model, [locate])


if __name__ == "__main__":
    for build in [build_agent, build_graph]:
        model = chat(
            request("locate", "lookup", symbol="PLAN_LIMIT"),
            "billing.py",
            live="--live" in sys.argv,
        )
        app = build(model)
        print(build.__name__)
        for step in app.stream(
            {
                "messages": [
                    ("user", "Use locate to find PLAN_LIMIT. Report the filename.")
                ]
            },
            {"recursion_limit": 8},
            stream_mode="updates",
        ):
            for node, update in step.items():
                print(node, [(m.type, m.content) for m in update.get("messages", [])])
