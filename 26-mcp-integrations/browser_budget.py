"""Run LangChain's actual call limits against a scripted, local browser loop."""

from langchain.agents import create_agent
from langchain.agents.middleware import (
    ModelCallLimitMiddleware,
    ToolCallLimitMiddleware,
)
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.tools import tool


class PageReader(BaseChatModel):
    """A repeatable model substitute. The agent and middleware run normally."""

    @property
    def _llm_type(self):
        return "scripted-reader"

    def bind_tools(self, tools, **kwargs):
        return self

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        attempts = sum(isinstance(m, ToolMessage) for m in messages)
        if attempts == 3:
            reply = AIMessage(content=messages[-1].content)
        else:
            call = {"name": "snapshot", "args": {}, "id": f"read_{attempts}"}
            reply = AIMessage(content="", tool_calls=[call])
        return ChatResult(generations=[ChatGeneration(message=reply)])


def read_page(model_cap, tool_cap):
    observations = []

    @tool
    def snapshot() -> str:
        """Read a simulated page that takes three polls to finish loading."""
        status = "Loading" if len(observations) < 2 else "Seats available: 7"
        observations.append(status)
        return status

    agent = create_agent(
        PageReader(),
        tools=[snapshot],
        middleware=[
            ModelCallLimitMiddleware(run_limit=model_cap, exit_behavior="end"),
            ToolCallLimitMiddleware(
                tool_name="snapshot", run_limit=tool_cap, exit_behavior="end"
            ),
        ],
    )
    state = agent.invoke(
        {"messages": [{"role": "user", "content": "Read seat availability."}]}
    )
    print("Model/tool limits", model_cap, tool_cap, "observations", observations)
    print("Final message", state["messages"][-1].content)
    assert len(observations) <= min(model_cap, tool_cap)


if __name__ == "__main__":
    for caps in [(2, 5), (15, 2), (15, 5)]:
        read_page(*caps)
