"""Natural-language workflow engine with SQLite checkpoints and connector boundary.

Models workflow states (DRAFT, READY_TO_TEST, READY_TO_RUN,
PAUSED, DELETED), tool-registry feasibility checks, test-mode editing/approval,
centralized connector OAuth refresh, and per-step message checkpoint/resume.
"""

from dataclasses import dataclass
import json
import sqlite3
from pathlib import Path
from tempfile import TemporaryDirectory

TOOL_REGISTRY = {
    "fetch_hn": "Fetch top Hacker News posts matching a topic",
    "summarize": "Summarize collected items into a short digest",
    "send_email": "Send an email digest through the user's connected mailbox",
}


class ConnectorGateway:
    """Routes all third-party calls so agent code never handles raw tokens."""

    def __init__(self):
        self.token_valid = False  # Force one 401 refresh on first invocation.
        self.refreshes = 0

    def invoke(self, tool_name, payload):
        if tool_name not in TOOL_REGISTRY:
            raise PermissionError(f"Tool not registered: {tool_name}")
        if not self.token_valid:
            # Simulates 401 -> centralized OAuth refresh inside the connector layer.
            self.refreshes += 1
            self.token_valid = True
        if tool_name == "fetch_hn":
            return {"items": ["Prefix caching cuts input cost", "OTel GenAI spans"]}
        if tool_name == "summarize":
            return {"digest": f"{len(payload.get('items', []))} AI items summarized"}
        if tool_name == "send_email":
            return {"status": "sent", "to": payload.get("to", "owner@example.com")}
        raise ValueError(f"Unhandled tool: {tool_name}")


@dataclass
class StepSpec:
    order: int
    instructions: str
    tool: str


class WorkflowEngine:
    def __init__(self, db_path, max_messages=6):
        self.db = sqlite3.connect(db_path)
        self.max_messages = max_messages
        self.connector = ConnectorGateway()
        self.db.executescript(
            """
            CREATE TABLE IF NOT EXISTS workflow (
                id TEXT PRIMARY KEY,
                prompt TEXT NOT NULL,
                state TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS step (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                wf_id TEXT NOT NULL,
                step_order INTEGER NOT NULL,
                instructions TEXT NOT NULL,
                tool TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS wf_execution (
                id TEXT PRIMARY KEY,
                wf_id TEXT NOT NULL,
                state TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS step_execution (
                wf_exec_id TEXT NOT NULL,
                step_order INTEGER NOT NULL,
                messages_json TEXT NOT NULL,
                state TEXT NOT NULL,
                PRIMARY KEY (wf_exec_id, step_order)
            );
            """
        )

    def close(self):
        self.db.close()

    def create_draft(self, wf_id, prompt, planned_steps):
        self.db.execute(
            "INSERT INTO workflow VALUES (?, ?, ?)", (wf_id, prompt, "DRAFT")
        )
        missing = [s.tool for s in planned_steps if s.tool not in TOOL_REGISTRY]
        if missing:
            self.db.commit()
            return f"{wf_id} stayed DRAFT: missing tools {missing}"
        for step in planned_steps:
            self.db.execute(
                "INSERT INTO step(wf_id, step_order, instructions, tool) VALUES (?, ?, ?, ?)",
                (wf_id, step.order, step.instructions, step.tool),
            )
        self.db.execute(
            "UPDATE workflow SET state='READY_TO_TEST' WHERE id=?", (wf_id,)
        )
        self.db.commit()
        return f"{wf_id} -> READY_TO_TEST ({len(planned_steps)} feasible steps)"

    def edit_step_in_test(self, wf_id, step_order, new_instructions):
        state = self._state(wf_id)
        if state != "READY_TO_TEST":
            return f"Cannot edit {wf_id} in state {state}"
        self.db.execute(
            "UPDATE step SET instructions=? WHERE wf_id=? AND step_order=?",
            (new_instructions, wf_id, step_order),
        )
        self.db.commit()
        return f"{wf_id} step {step_order} updated in READY_TO_TEST"

    def set_state(self, wf_id, target):
        allowed = {
            "READY_TO_TEST": {"READY_TO_RUN", "DELETED"},
            "READY_TO_RUN": {"PAUSED", "DELETED"},
            "PAUSED": {"READY_TO_RUN", "DELETED"},
        }
        current = self._state(wf_id)
        if target not in allowed.get(current, set()):
            return f"Blocked transition {current} -> {target}"
        self.db.execute("UPDATE workflow SET state=? WHERE id=?", (target, wf_id))
        self.db.commit()
        return f"{wf_id}: {current} -> {target}"

    def run_execution(self, wf_id, exec_id, crash_after_step=None):
        state = self._state(wf_id)
        if state != "READY_TO_RUN":
            return f"Skipped {exec_id}: workflow {wf_id} is {state}"
        self.db.execute(
            "INSERT OR IGNORE INTO wf_execution VALUES (?, ?, ?)",
            (exec_id, wf_id, "RUNNING"),
        )
        steps = self.db.execute(
            "SELECT step_order, instructions, tool FROM step WHERE wf_id=? ORDER BY step_order",
            (wf_id,),
        ).fetchall()
        done_rows = self.db.execute(
            "SELECT step_order, messages_json FROM step_execution WHERE wf_exec_id=? AND state='COMPLETE' ORDER BY step_order",
            (exec_id,),
        ).fetchall()
        completed = {row[0] for row in done_rows}
        messages = json.loads(done_rows[-1][1]) if done_rows else []
        payload = {"to": "owner@example.com"}
        for prior in messages:
            payload.update(prior["result"])

        for order, instructions, tool in steps:
            if order in completed:
                print(f"  [resume] skip completed step {order} ({tool})")
                continue
            if len(messages) >= self.max_messages:
                raise RuntimeError("Context message limit reached")
            result = self.connector.invoke(tool, payload)
            payload.update(result)
            messages.append({"step": order, "tool": tool, "note": instructions, "result": result})
            self.db.execute(
                "INSERT OR REPLACE INTO step_execution VALUES (?, ?, ?, ?)",
                (exec_id, order, json.dumps(messages), "COMPLETE"),
            )
            self.db.commit()
            print(f"  [checkpoint] step {order} ({tool}) -> {result}")
            if crash_after_step == order:
                raise InterruptedError(f"Worker crashed after step {order}")

        self.db.execute(
            "UPDATE wf_execution SET state='COMPLETE' WHERE id=?", (exec_id,)
        )
        self.db.commit()
        return f"{exec_id} COMPLETE (messages={len(messages)}, oauth_refreshes={self.connector.refreshes})"

    def _state(self, wf_id):
        row = self.db.execute("SELECT state FROM workflow WHERE id=?", (wf_id,)).fetchone()
        if not row:
            raise KeyError(f"Unknown workflow: {wf_id}")
        return row[0]


if __name__ == "__main__":
    with TemporaryDirectory() as folder:
        engine = WorkflowEngine(Path(folder) / "workflows.db")
        try:
            # Failure case: missing tool blocks promotion out of DRAFT.
            print(
                engine.create_draft(
                    "wf-bad",
                    "Launch a rocket at 9am",
                    [StepSpec(1, "Ignite boosters", "launch_rocket")],
                )
            )
            # Happy path: DRAFT -> READY_TO_TEST -> edit -> READY_TO_RUN -> crash/resume -> PAUSED -> DELETED.
            steps = [
                StepSpec(1, "Fetch top AI posts on HN", "fetch_hn"),
                StepSpec(2, "Summarize into 3 bullets", "summarize"),
                StepSpec(3, "Email daily digest", "send_email"),
            ]
            print(engine.create_draft("wf-hn", "Daily HN AI digest", steps))
            print(engine.edit_step_in_test("wf-hn", 2, "Summarize into 2 crisp bullets"))
            print(engine.set_state("wf-hn", "READY_TO_RUN"))
            try:
                engine.run_execution("wf-hn", "exec-1", crash_after_step=1)
            except InterruptedError as err:
                print("  [error]", err)
            print(engine.run_execution("wf-hn", "exec-1"))
            print(engine.set_state("wf-hn", "PAUSED"))
            print(engine.run_execution("wf-hn", "exec-2"))
            print(engine.set_state("wf-hn", "DELETED"))
        finally:
            engine.close()
