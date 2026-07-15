"""Combine LangChain summaries with SQLite checkpoints."""

from langchain.agents import create_agent
from langchain.agents.middleware import SummarizationMiddleware
from langgraph.checkpoint.sqlite import SqliteSaver
from tempfile import TemporaryDirectory
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "01-llms"))
from chat_model import chat

config = {"configurable": {"thread_id": "restore"}}
with TemporaryDirectory() as tmp:
    db = str(Path(tmp) / "history.db")
    with SqliteSaver.from_conn_string(db) as saver:
        summary = SummarizationMiddleware(
            model=chat("Restore snapshot orders_07 within four hours."),
            trigger=("messages", 5),
            keep=("messages", 2),
        )
        agent = create_agent(
            chat("Saved", "Understood", "Use orders_07"),
            checkpointer=saver,
            middleware=[summary],
        )
        for question in [
            "Restore orders_07",
            "Deadline is four hours",
            "Which snapshot?",
        ]:
            result = agent.invoke({"messages": [("user", question)]}, config)
            print(question, "messages", len(result["messages"]))
    # Build a new agent with the same thread id and inspect its persisted context.
    with SqliteSaver.from_conn_string(db) as saver:
        reopened = create_agent(chat("Ready"), checkpointer=saver)
        history = reopened.get_state(config).values["messages"]
        print([(m.type, m.content) for m in history])
        assert any(
            "four hours" in str(m.content) and "orders_07" in str(m.content)
            for m in history
        )
