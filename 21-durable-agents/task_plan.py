"""SQLite-backed task plan persistence with DAG dependency scheduling and crash recovery.

Persists a long-running task graph (`.assistant/tasks.db` in WAL mode):
- Validates that a multi-step plan forms an acyclic DAG before saving.
- Persists `projects` and `tasks` rows with `depends_on`, `status`, `retry_count` and `result`.
- Computes ready tasks (enabling parallel execution of independent steps).
- Survives simulated process restart by reloading `/task_status` from SQLite.
- Handles retry exhaustion by transitioning a failed step to `failed` and marking
  downstream dependants `blocked`.

Approval and recovery:
- `[A]pprove / [M]odify / [R]eject` plan gate before anything is persisted.
- `RecoveryManager`-style orphan reset: a single-process restart flips stale
  `in_progress` rows back to `pending` so they run again.
- `PRIOR TASK OUTPUTS` from `get_dep_results` are injected into each task prompt.
- Empty-output guard plus an LLM-as-judge `score >= 6` acceptance check; here the judge is
  a deterministic simulated scorer.
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from enum import Enum
import json
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
import uuid


class TaskStatus(str, Enum):
    PENDING = "pending"
    IN_PROGRESS = "in_progress"
    COMPLETED = "completed"
    FAILED = "failed"
    BLOCKED = "blocked"
    SKIPPED = "skipped"


@dataclass(frozen=True)
class PlannedTask:
    id: str
    title: str
    task_type: str
    depends_on: list[str]
    output_files: list[str]
    max_retries: int = 2


def validate_dag(tasks: list[PlannedTask]) -> None:
    """Verify all dependency IDs exist and the task graph contains no cycles."""
    by_id = {t.id: t for t in tasks}
    if len(by_id) != len(tasks):
        raise ValueError("Duplicate task ID")
    for task in tasks:
        for dep in task.depends_on:
            if dep not in by_id:
                raise ValueError(f"Task '{task.id}' depends on unknown task '{dep}'")

    visiting: set[str] = set()
    visited: set[str] = set()

    def _dfs(node: str) -> None:
        if node in visiting:
            raise ValueError(f"Cyclic dependency detected involving '{node}'")
        if node in visited:
            return
        visiting.add(node)
        for dep in by_id[node].depends_on:
            _dfs(dep)
        visiting.remove(node)
        visited.add(node)

    for task in tasks:
        _dfs(task.id)


class SQLiteTaskStore:
    """Crash-safe SQLite WAL persistence for long-running task plans."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    @contextmanager
    def _conn(self):
        conn = sqlite3.connect(self.db_path, timeout=10)
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA foreign_keys=ON")
        conn.row_factory = sqlite3.Row
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def _init_schema(self) -> None:
        with self._conn() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS projects (
                    id         TEXT PRIMARY KEY,
                    name       TEXT NOT NULL,
                    goal       TEXT NOT NULL,
                    status     TEXT DEFAULT 'approved'
                );
                CREATE TABLE IF NOT EXISTS tasks (
                    id              TEXT PRIMARY KEY,
                    project_id      TEXT REFERENCES projects(id),
                    title           TEXT NOT NULL,
                    task_type       TEXT NOT NULL,
                    status          TEXT DEFAULT 'pending',
                    depends_on      TEXT DEFAULT '[]',
                    output_files    TEXT DEFAULT '[]',
                    retry_count     INTEGER DEFAULT 0,
                    max_retries     INTEGER DEFAULT 2,
                    result          TEXT,
                    error           TEXT,
                    execution_order INTEGER DEFAULT 0
                );
                """
            )

    def create_project(self, name: str, goal: str, tasks: list[PlannedTask]) -> str:
        validate_dag(tasks)
        project_id = f"proj_{uuid.uuid4().hex[:8]}"
        with self._conn() as conn:
            conn.execute(
                "INSERT INTO projects(id, name, goal, status) VALUES (?, ?, ?, 'approved')",
                (project_id, name, goal),
            )
            for idx, task in enumerate(tasks):
                conn.execute(
                    """
                    INSERT INTO tasks
                        (id, project_id, title, task_type, depends_on, output_files, max_retries, execution_order)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        task.id,
                        project_id,
                        task.title,
                        task.task_type,
                        json.dumps(task.depends_on),
                        json.dumps(task.output_files),
                        task.max_retries,
                        idx,
                    ),
                )
        return project_id

    def get_ready_tasks(self, project_id: str) -> list[dict]:
        """Return PENDING tasks whose dependencies are all COMPLETED or SKIPPED."""
        with self._conn() as conn:
            rows = conn.execute(
                "SELECT * FROM tasks WHERE project_id = ? ORDER BY execution_order",
                (project_id,),
            ).fetchall()
        done = {r["id"] for r in rows if r["status"] in (TaskStatus.COMPLETED, TaskStatus.SKIPPED)}
        ready = []
        for row in rows:
            if row["status"] != TaskStatus.PENDING:
                continue
            deps = json.loads(row["depends_on"])
            if all(dep in done for dep in deps):
                ready.append(dict(row))
        return ready

    def claim_task(self, task_id: str) -> bool:
        with self._conn() as conn:
            cur = conn.execute(
                "UPDATE tasks SET status = 'in_progress' WHERE id = ? AND status = 'pending'",
                (task_id,),
            )
            return cur.rowcount == 1

    def complete_task(self, task_id: str, result: str) -> None:
        with self._conn() as conn:
            conn.execute(
                "UPDATE tasks SET status = 'completed', result = ? WHERE id = ?",
                (result, task_id),
            )

    def fail_task(self, task_id: str, error: str) -> str:
        """Increment retry_count; re-queue as pending while retries remain, else mark failed."""
        with self._conn() as conn:
            conn.execute(
                """
                UPDATE tasks
                SET retry_count = retry_count + 1,
                    error       = ?,
                    status      = CASE
                        WHEN retry_count + 1 < max_retries THEN 'pending'
                        ELSE 'failed'
                    END
                WHERE id = ?
                """,
                (error, task_id),
            )
            status = conn.execute("SELECT status FROM tasks WHERE id = ?", (task_id,)).fetchone()["status"]
        return status

    def block_downstream(self, project_id: str, failed_task_id: str) -> list[str]:
        """Mark pending tasks that transitively depend on a failed task as BLOCKED."""
        blocked: list[str] = []
        with self._conn() as conn:
            rows = conn.execute(
                "SELECT id, status, depends_on FROM tasks WHERE project_id = ? ORDER BY execution_order",
                (project_id,),
            ).fetchall()
            poisoned = {failed_task_id}
            # Plans need not be listed in topological order.
            children = {}
            for row in rows:
                if row["status"] == TaskStatus.PENDING:
                    for parent in json.loads(row["depends_on"]):
                        children.setdefault(parent, []).append(row["id"])
            queue = [failed_task_id]
            for parent in queue:
                for child in children.get(parent, []):
                    if child not in poisoned:
                        poisoned.add(child)
                        queue.append(child)
                        blocked.append(child)
            conn.executemany(
                "UPDATE tasks SET status = 'blocked', error = ? WHERE id = ? AND status = 'pending'",
                [(f"Dependency {failed_task_id} failed", child) for child in blocked],
            )
        return blocked

    def recover_orphans(self, project_id: str) -> list[str]:
        """Single-process restart: anything still in_progress was interrupted -> pending."""
        with self._conn() as conn:
            rows = conn.execute(
                "SELECT id FROM tasks WHERE project_id = ? AND status = 'in_progress'", (project_id,)
            ).fetchall()
            conn.execute(
                "UPDATE tasks SET status = 'pending' WHERE project_id = ? AND status = 'in_progress'",
                (project_id,),
            )
        return [r["id"] for r in rows]

    def get_dep_results(self, task_id: str) -> dict[str, str]:
        with self._conn() as conn:
            deps = json.loads(conn.execute("SELECT depends_on FROM tasks WHERE id = ?", (task_id,)).fetchone()[0])
            rows = conn.execute(
                f"SELECT id, result FROM tasks WHERE id IN ({','.join('?' * len(deps))})", deps
            ).fetchall() if deps else []
        return {r["id"]: r["result"] for r in rows}

    def status_report(self, project_id: str) -> list[tuple[str, str, str, int]]:
        with self._conn() as conn:
            rows = conn.execute(
                "SELECT id, title, status, retry_count FROM tasks WHERE project_id = ? ORDER BY execution_order",
                (project_id,),
            ).fetchall()
        return [(r["id"], r["title"], r["status"], r["retry_count"]) for r in rows]


def review_plan(plan: list[PlannedTask], decisions: list[tuple[str, str]]) -> list[PlannedTask] | None:
    """Scripted [A]pprove / [M]odify / [R]eject gate; nothing is persisted until approval."""
    for version, (choice, note) in enumerate(decisions, start=1):
        print(f"  Plan v{version} ({len(plan)} tasks) -> [{choice}] {note}")
        if choice == "R":
            return None
        if choice == "M":
            plan = [t for t in plan if t.id != note.split()[-1]]
            validate_dag(plan)
        if choice == "A":
            return plan
    return None


def simulated_judge(task: dict, output: str) -> int:
    """SIMULATED LLM-as-judge: score 0-10 by checking the task's declared output files."""
    files = json.loads(task["output_files"])
    return 10 * sum(f in output for f in files) // max(len(files), 1)


def execute(store: SQLiteTaskStore, task: dict, output: str) -> str:
    if not store.claim_task(task["id"]):
        return "already claimed"
    prior = store.get_dep_results(task["id"])
    if prior:
        print(f"    PRIOR TASK OUTPUTS for {task['id']}: {prior}")
    if not output.strip():
        return f"empty output -> {store.fail_task(task['id'], 'empty output')}"
    score = simulated_judge(task, output)
    if score < 6:
        return f"judge score {score} < 6 -> {store.fail_task(task['id'], f'judge score {score}')}"
    store.complete_task(task["id"], output)
    return f"completed (judge score {score})"


def main() -> None:
    plan = [
        PlannedTask("task_001", "Design audit & billing schema", "design", [], ["docs/arch.md"]),
        PlannedTask("task_002", "Implement SQLite audit store", "implement", ["task_001"], ["audit_store.py"]),
        PlannedTask("task_003", "Configure billing webhook", "configure", ["task_001"], ["webhook.yaml"]),
        PlannedTask("task_004", "Wire audit hooks into billing", "integrate", ["task_002", "task_003"], ["billing.py"]),
        PlannedTask("task_005", "Verify end-to-end replay tests", "test", ["task_004"], ["verify_replay.py"]),
        PlannedTask("task_006", "Deploy to production", "deploy", ["task_005"], ["deploy.log"]),
    ]

    cyclic = [
        PlannedTask("a", "Step A", "design", ["b"], []),
        PlannedTask("b", "Step B", "implement", ["a"], []),
    ]
    try:
        validate_dag(cyclic)
    except ValueError as err:
        print("DAG validation check -> REJECTED:", err)

    print("\nPlan approval gate:")
    plan = review_plan(plan, [("M", "no unattended deploys: drop task_006"), ("A", "approved")])

    with TemporaryDirectory() as tmp:
        db_path = Path(tmp) / ".assistant" / "tasks.db"
        store = SQLiteTaskStore(db_path)
        project_id = store.create_project("billing-audit", "Add durable audit trail to billing", plan)
        print(f"Persisted plan {project_id} to .assistant/tasks.db ({len(plan)} tasks)")

        print("\nReady initially:", [t["id"] for t in store.get_ready_tasks(project_id)])
        print("  task_001 ->", execute(store, store.get_ready_tasks(project_id)[0], "Wrote docs/arch.md"))
        print("Ready after task_001 (parallel):", [t["id"] for t in store.get_ready_tasks(project_id)])
        if not store.claim_task("task_002"):
            raise RuntimeError("Unexpected duplicate claim")
        print("  task_002 claimed ... process crashes mid-task (row left in_progress)")

        restarted = SQLiteTaskStore(db_path)
        print("\nRestart -> recovered orphaned tasks:", restarted.recover_orphans(project_id))
        ready = {t["id"]: t for t in restarted.get_ready_tasks(project_id)}
        print("Ready after recovery:", list(ready))
        print("  task_002 attempt 1 ->", execute(restarted, ready["task_002"], "   "))
        ready = {t["id"]: t for t in restarted.get_ready_tasks(project_id)}
        print("  task_002 attempt 2 ->", execute(restarted, ready["task_002"], "Created audit_store.py"))

        for attempt in (1, 2):
            task = {t["id"]: t for t in restarted.get_ready_tasks(project_id)}["task_003"]
            status = execute(restarted, task, "Notes about webhooks, no config file")
            print(f"  task_003 attempt {attempt} -> {status}")
        print("Downstream tasks blocked:", restarted.block_downstream(project_id, "task_003"))

        print("\nFinal /task_status:")
        for tid, title, status, retries in restarted.status_report(project_id):
            print(f"  {tid:8s} | {status:11s} | retries={retries} | {title}")


if __name__ == "__main__":
    main()
