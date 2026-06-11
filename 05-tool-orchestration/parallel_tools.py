"""Match concurrent LangGraph ToolNode results to calls."""

from langchain.tools import tool
from langchain.messages import AIMessage
from langgraph.graph import StateGraph, MessagesState, START, END
from langgraph.prebuilt import ToolNode


@tool
def availability(city: str) -> int:
    """Look up remaining seats by city."""
    return {"Pune": 3, "London": 0}[city]


calls = [
    dict(name="availability", args={"city": city}, id=f"lookup-{city}")
    for city in ["Pune", "London", "Oslo"]
]
node = ToolNode([availability], handle_tool_errors=(KeyError,))
builder = StateGraph(MessagesState)
builder.add_node("tools", node)
builder.add_edge(START, "tools")
builder.add_edge("tools", END)
result = builder.compile().invoke(
    {"messages": [AIMessage(content="", tool_calls=calls)]}
)
by_id = {m.tool_call_id: m for m in result["messages"] if m.type == "tool"}
for call in calls:
    msg = by_id[call["id"]]
    print(
        call["args"]["city"], msg.content if msg.status == "success" else "unavailable"
    )
assert by_id["lookup-London"].content == "0"
assert by_id["lookup-Oslo"].status == "error"
