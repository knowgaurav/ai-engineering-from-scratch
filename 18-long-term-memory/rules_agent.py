"""Persist LangChain tool preferences with LangGraph stores."""

from dataclasses import dataclass
from tempfile import TemporaryDirectory
from langchain.agents import create_agent
from langchain.tools import tool, ToolRuntime
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.store.sqlite import SqliteStore
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "01-llms"))
from chat_model import chat, request


@dataclass(frozen=True)
class User:
    user_id: str


@tool
def remember(style: str, runtime: ToolRuntime[User]) -> str:
    """Save the user's requested response style."""
    runtime.store.put(
        ("preferences", runtime.context.user_id), "style", {"format": style}
    )
    return "saved"


@tool
def recall(runtime: ToolRuntime[User]) -> str:
    """Read the current user's preferred style."""
    item = runtime.store.get(("preferences", runtime.context.user_id), "style")
    return item.value["format"] if item else "unset"


with TemporaryDirectory() as tmp:
    for user, thread, instruction, call, expected in [
        (
            "maya",
            "1",
            "Save bullet format",
            request("remember", "set", style="bullets"),
            "saved",
        ),
        ("maya", "2", "My format?", request("recall", "read"), "bullets"),
        ("lee", "1", "My format?", request("recall", "read2"), "unset"),
    ]:
        with (
            SqliteSaver.from_conn_string(tmp + "/threads.db") as saver,
            SqliteStore.from_conn_string(tmp + "/prefs.db") as store,
        ):
            store.setup()
            agent = create_agent(
                chat(call, "Done"),
                [remember, recall],
                context_schema=User,
                store=store,
                checkpointer=saver,
            )
            config = {"configurable": {"thread_id": user + ":" + thread}}
            result = agent.invoke(
                {"messages": [("user", instruction)]}, config, context=User(user)
            )
            observed = result["messages"][-2].content
            print(user, thread, observed)
            assert observed == expected
