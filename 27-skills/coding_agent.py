"""Resume a LangChain coding agent from LangGraph SQLite."""

import re
from langchain_core.documents import Document
from tempfile import TemporaryDirectory
from langchain.agents import create_agent
from langchain.agents.middleware import (
    HumanInTheLoopMiddleware,
    ModelCallLimitMiddleware,
    ToolCallLimitMiddleware,
)
from langchain.tools import tool, ToolRuntime
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.types import Command
from skills import SkillRegistry
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "01-llms"))
sys.path.insert(0, str(ROOT / "06-rag"))
from chat_model import chat, request
from retriever_agent import search_tool


def build(model, registry, output, search, db):
    @tool
    def load_skill(name: str) -> str:
        """Read the selected skill instructions."""
        return registry.load_skill(name)

    @tool
    def save_note(limit: int, runtime: ToolRuntime) -> str:
        """Write the approved seat limit after checking its source."""
        for msg in reversed(runtime.state["messages"]):
            if msg.type != "tool" or msg.name != "search_code":
                continue
            for item in msg.artifact or []:
                # SQLite can restore nested artifacts as dictionaries.
                doc = Document.model_validate(item)
                if doc.metadata["file"] != "billing.py":
                    continue
                match = re.search(r"^PLAN_LIMIT = (\d+)$", doc.page_content, re.M)
                if match and int(match[1]) == limit:
                    output.write_text(f"Seat limit: {limit} (billing.py)\n")
                    return "Saved the verified limit"
        return "No matching evidence. Nothing saved."

    return create_agent(
        model,
        [load_skill, search, save_note],
        checkpointer=db,
        system_prompt=registry.build_skills_prompt(),
        middleware=[
            ModelCallLimitMiddleware(run_limit=6, exit_behavior="end"),
            ToolCallLimitMiddleware(
                tool_name="search_code", run_limit=2, exit_behavior="end"
            ),
            HumanInTheLoopMiddleware(
                interrupt_on={"save_note": {"allowed_decisions": ["approve", "reject"]}}
            ),
        ],
    )


def run():
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        folder = root / "skills" / "quota"
        folder.mkdir(parents=True)
        (folder / "SKILL.md").write_text(
            "---\nname: quota\ndescription: Document the seat cap\n---\nSearch billing.py for PLAN_LIMIT. Save that number using save_note."
        )
        registry = SkillRegistry(folder.parent)
        registry.discover()
        output = root / "limit.md"
        search = search_tool()
        config = {"configurable": {"thread_id": "quota-brief"}, "recursion_limit": 30}
        path = str(root / "runs.db")
        # Simulate only the model decisions. Tool results and checkpoints are real.
        live = "--live" in sys.argv
        mismatch = "--mismatch" in sys.argv
        model = chat(
            request("load_skill", "s1", name="quota"),
            request("search_code", "s2", query="seat quota PLAN_LIMIT in billing"),
            request("save_note", "s3", limit=11 if mismatch else 10),
            live=live,
        )
        with SqliteSaver.from_conn_string(path) as db:
            agent = build(model, registry, output, search, db)
            paused = agent.invoke(
                {"messages": [("user", "Document the seat quota.")]}, config
            )
            if not paused.get("__interrupt__"):
                print("No save proposed.", paused["messages"][-1].content)
                if not live:
                    raise RuntimeError("Expected approval request")
                return
            actions = paused["__interrupt__"][0].value["action_requests"]
            print("Loaded", registry.loaded_bodies, "pending", actions)
            assert not output.exists()
        # Recreate the agent with a fresh database connection before deciding.
        decision = "reject" if "--reject" in sys.argv else "approve"
        if live and decision != "reject":
            decision = (
                "approve"
                if input("Approve the displayed temporary write? [y/N] ")
                .strip()
                .lower()
                == "y"
                else "reject"
            )
        with SqliteSaver.from_conn_string(path) as db:
            agent = build(
                chat("Review finished.", live=live), registry, output, search, db
            )
            result = agent.invoke(
                Command(
                    resume={"decisions": [{"type": decision} for action in actions]}
                ),
                config,
            )
            print(
                "Tool history", [m.name for m in result["messages"] if m.type == "tool"]
            )
            print(output.read_text() if output.exists() else "No file written")
            if live:
                if result.get("__interrupt__"):
                    print("Additional request pending. Stopping here.")
                return
            assert output.exists() == (decision == "approve" and not mismatch)
            assert registry.loaded_bodies == ["quota"]


if __name__ == "__main__":
    run()
