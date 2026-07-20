"""Build a LangGraph proposal and critique loop."""

from typing import TypedDict
from langgraph.graph import StateGraph, START, END
from correct_quote import propose, check, PRICES


class Quote(TypedDict):
    feedback: dict
    draft: dict
    remaining: int


def revise(state):
    return {"draft": propose(state["feedback"]), "remaining": state["remaining"] - 1}


def route(state):
    if not state["feedback"]:
        return END
    return "propose" if state["remaining"] else END


builder = StateGraph(Quote)
builder.add_node("propose", revise)
builder.add_node("critique", lambda s: {"feedback": check(s["draft"])})
builder.add_edge(START, "propose")
builder.add_edge("propose", "critique")
builder.add_conditional_edges("critique", route)
app = builder.compile()
for budget in [1, 2]:
    result = app.invoke({"feedback": {}, "remaining": budget})
    if result["feedback"]:
        print("Needs review", result["feedback"])
    else:
        print("Verified total", sum(PRICES[k] * v for k, v in result["draft"].items()))
