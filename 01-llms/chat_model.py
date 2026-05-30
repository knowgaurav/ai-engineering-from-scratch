"""Choose a LangChain chat model and inspect messages."""

import os
import sys
from langchain.chat_models import init_chat_model
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, ChatResult


def request(tool_name, call_id, **args):
    """A scripted model decision. LangChain still validates and runs the tool."""
    return AIMessage(
        content="", tool_calls=[dict(name=tool_name, id=call_id, args=args)]
    )


class Replay(BaseChatModel):
    """Return explicit model turns in order. Fail if the agent loops unexpectedly."""

    turns: list[AIMessage]
    cursor: int = 0

    @property
    def _llm_type(self):
        return "local-replay"

    def bind_tools(self, tools, **kwargs):
        # No inference here. The scripted turns already contain their tool names.
        return self

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        if self.cursor >= len(self.turns):
            raise RuntimeError(
                "No scripted model turn left. Inspect the preceding messages."
            )
        reply = self.turns[self.cursor].model_copy(deep=True)
        self.cursor += 1
        return ChatResult(generations=[ChatGeneration(message=reply)])


def chat(*turns, live=False):
    if live:
        return init_chat_model(
            os.environ["OPENAI_MODEL"],
            model_provider="openai",
            temperature=0,
            max_retries=0,
            timeout=30,
        )
    return Replay(
        turns=[AIMessage(content=m) if isinstance(m, str) else m for m in turns]
    )


if __name__ == "__main__":
    model = chat("mixed", live="--live" in sys.argv)
    result = model.invoke(
        [
            ("system", "Return positive, mixed or negative."),
            ("user", "Great screen, poor battery."),
        ]
    )
    print(result.type, result.content)
    print("Provider token usage", result.usage_metadata or "unavailable during replay")
