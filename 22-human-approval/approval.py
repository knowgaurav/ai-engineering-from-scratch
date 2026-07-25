"""Human-in-the-loop interrupts with per-tool policies, a SQLite checkpointer and resume.

Simulates per-tool approval decisions without calling a model:
- `INTERRUPT_ON` mirrors per-tool policies: writes allow approve/edit/reject, `delete_file`
  allows approve/reject only, `run_terminal_command` interrupts only when a dangerous-command
  predicate matches, and `ask_user` accepts a free-text response.
- The scripted "model" proposes tool calls in order. Safe calls run immediately; gated calls
  stop the run and checkpoint the pending action to SQLite (`thread_id` + revision).
- A fresh process reloads the checkpoint and resumes with decisions: an unsafe edit is
  revalidated and refused, a valid edit bumps the revision, a stale approval is ignored, the
  current revision is approved, and rejections are fed back as tool results.
- Completed steps are never repeated after resume, and every decision is persisted with
  secrets redacted before it reaches the audit table.
"""

from __future__ import annotations

import json
import re
import sqlite3
from pathlib import Path
from tempfile import TemporaryDirectory

DANGEROUS = ("rm ", "drop table", "truncate table", "shutdown", "mkfs")
SECRET = re.compile(r"sk-[A-Za-z0-9]{20,}")


def is_dangerous(args: dict) -> bool:
    return any(p in args.get("command", "").lower() for p in DANGEROUS)


INTERRUPT_ON = {
    "write_file": {"allowed": {"approve", "edit", "reject"}},
    "delete_file": {"allowed": {"approve", "reject"}},
    "run_terminal_command": {"allowed": {"approve", "edit", "reject"}, "when": is_dangerous},
    "ask_user": {"allowed": {"respond"}},
}

# Scripted proposals stand in for model tool calls (no API key needed).
PLAN = [
    ("list_files", {"path": "."}),
    ("write_file", {"path": "notes/release.md", "content": "v2 ships Friday. key=sk-" + "a" * 24}),
    ("run_terminal_command", {"command": "pytest -q"}),
    ("run_terminal_command", {"command": "rm -rf build"}),
    ("delete_file", {"path": "old.log"}),
]


def safe_resolve(root: Path, rel: str) -> Path:
    """Reject paths that escape the workspace root (e.g. ../../etc/passwd)."""
    candidate = (root / rel).resolve()
    candidate.relative_to(root.resolve())  # raises ValueError when outside the root
    return candidate


def redact(value):
    return json.loads(SECRET.sub("[REDACTED_API_KEY]", json.dumps(value)))


class Checkpointer:
    """Minimal stand-in for LangGraph's SqliteSaver: state keyed by thread_id."""

    def __init__(self, db: Path):
        self.db = db
        with sqlite3.connect(db) as c:
            c.execute("CREATE TABLE IF NOT EXISTS checkpoints(thread_id TEXT PRIMARY KEY, state TEXT)")
            c.execute(
                "CREATE TABLE IF NOT EXISTS decisions(thread_id TEXT, step INT, revision INT,"
                " decision TEXT, outcome TEXT, args TEXT)"
            )

    def save(self, thread_id, state):
        with sqlite3.connect(self.db) as c:
            c.execute("INSERT OR REPLACE INTO checkpoints VALUES (?, ?)", (thread_id, json.dumps(state)))

    def load(self, thread_id):
        with sqlite3.connect(self.db) as c:
            row = c.execute("SELECT state FROM checkpoints WHERE thread_id = ?", (thread_id,)).fetchone()
        return json.loads(row[0]) if row else None

    def log(self, thread_id, step, revision, decision, outcome, args):
        with sqlite3.connect(self.db) as c:
            c.execute(
                "INSERT INTO decisions VALUES (?, ?, ?, ?, ?, ?)",
                (thread_id, step, revision, decision, outcome, json.dumps(redact(args))),
            )

    def audit(self, thread_id):
        with sqlite3.connect(self.db) as c:
            return c.execute(
                "SELECT step, revision, decision, outcome, args FROM decisions WHERE thread_id = ?",
                (thread_id,),
            ).fetchall()


class Agent:
    def __init__(self, root: Path, checkpointer: Checkpointer | None):
        self.root, self.cp, self.executed = root, checkpointer, []

    def _execute(self, state, name, args, note=""):
        self.executed.append(name)
        state["messages"].append(f"{name}({redact(args)}) -> {note or 'ok'}")
        state["step"] += 1

    def _run(self, thread_id, state):
        while state["step"] < len(PLAN):
            name, args = PLAN[state["step"]]
            args = state.get("pending", {}).get("args", args)
            policy = INTERRUPT_ON.get(name)
            if policy and policy.get("when", lambda a: True)(args):
                if self.cp is None:
                    raise RuntimeError("Interrupts need a checkpointer + thread_id to resume")
                state["pending"] = {"name": name, "args": args, "revision": state.get("pending", {}).get("revision", 1)}
                self.cp.save(thread_id, state)
                return {"interrupt": state["pending"], "allowed": sorted(policy["allowed"])}
            self._execute(state, name, args)
            state.pop("pending", None)
        self.cp and self.cp.save(thread_id, state)
        return {"done": state["messages"]}

    def invoke(self, thread_id):
        return self._run(thread_id, {"step": 0, "messages": []})

    def resume(self, thread_id, decision, revision, edited_args=None, message=""):
        state = self.cp.load(thread_id)
        pending = state.get("pending")
        if not pending or revision != pending["revision"]:
            self.cp.log(thread_id, state["step"], revision, decision, "ignored_stale", {})
            return {"ignored": f"stale decision for revision {revision}"}
        name, allowed = pending["name"], INTERRUPT_ON[pending["name"]]["allowed"]
        if decision not in allowed:
            self.cp.log(thread_id, state["step"], revision, decision, "not_allowed", pending["args"])
            return {"error": f"{decision!r} not allowed for {name}; allowed={sorted(allowed)}"}
        if decision == "edit":
            try:
                if "path" in edited_args:
                    safe_resolve(self.root, edited_args["path"])
            except ValueError:
                self.cp.log(thread_id, state["step"], revision, "edit", "revalidation_failed", edited_args)
                return {"error": f"edit rejected: {edited_args['path']} escapes workspace", "still_pending": revision}
            pending.update(args=edited_args, revision=revision + 1)
            self.cp.log(thread_id, state["step"], revision, "edit", f"revision->{revision + 1}", edited_args)
            self.cp.save(thread_id, state)
            return {"interrupt": pending, "allowed": sorted(allowed)}
        self.cp.log(thread_id, state["step"], revision, decision, decision, pending["args"])
        if decision == "reject":
            state["messages"].append(f"{name} rejected by human: {message}")
            state["step"] += 1
            state.pop("pending")
        else:  # approve
            self._execute(state, name, pending["args"], f"approved r{revision}")
            state.pop("pending")
        return self._run(thread_id, state)


def main() -> None:
    with TemporaryDirectory() as tmp:
        root = Path(tmp) / "workspace"
        root.mkdir()
        db = Path(tmp) / "checkpoints.db"

        print("1) Without a checkpointer the interrupt cannot be resumed:")
        try:
            Agent(root, None).invoke("t0")
        except RuntimeError as err:
            print("  RuntimeError:", err)

        print("\n2) First invoke: safe list_files runs, write_file pauses")
        first = Agent(root, Checkpointer(db))
        out = first.invoke("thread-42")
        print("  executed:", first.executed, "| interrupt:", redact(out["interrupt"]), out["allowed"])

        print("\n3) New process, same thread_id: review the SAME pending action")
        agent = Agent(root, Checkpointer(db))
        print("  edit -> ../../etc/passwd :", agent.resume("thread-42", "edit", 1, {"path": "../../etc/passwd", "content": "key=sk-" + "b" * 24}))
        out = agent.resume("thread-42", "edit", 1, {"path": "notes/release.md", "content": "v2 ships Friday."})
        print("  edit -> safe content     :", out["interrupt"])
        print("  approve stale revision 1 :", agent.resume("thread-42", "approve", 1))
        out = agent.resume("thread-42", "approve", 2)
        print("  approve revision 2       -> next interrupt:", out["interrupt"]["args"], "(pytest ran without a pause)")
        out = agent.resume("thread-42", "reject", 1, message="Never delete build outputs; use make clean")
        print("  reject rm -rf build      -> next interrupt:", out["interrupt"]["name"], out["allowed"])
        print("  edit delete_file         :", agent.resume("thread-42", "edit", 1, {"path": "keep.log"}))
        done = agent.resume("thread-42", "approve", 1)
        print("  approve delete_file      -> finished")
        print("  executed after resume:", agent.executed, "(list_files not repeated)")

        print("\n4) Final message history:")
        for m in done["done"]:
            print("  ", m)
        print("\n5) Persisted decision audit (secrets redacted):")
        for row in agent.cp.audit("thread-42"):
            print("  ", row)
        leaked = [r for r in agent.cp.audit("thread-42") if SECRET.search(r[4])]
        print("  audit rows containing a raw sk- key:", len(leaked))


if __name__ == "__main__":
    main()
