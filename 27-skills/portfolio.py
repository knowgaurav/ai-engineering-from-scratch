"""Build a portfolio card from real code, then recover an interrupted run.

Retrieval and disk writes are real. The planner, approval, file events and model
usage are scripted. No external service is called after the MiniLM download.
"""

import asyncio
from html import escape
from pathlib import Path
import sqlite3
import sys
from tempfile import TemporaryDirectory

from fastembed import TextEmbedding
from code_harness import ROOT, SAMPLE_REPO, LocalVectorStore, parse_file

sys.path.insert(0, str(ROOT / "21-durable-agents"))
sys.path.insert(0, str(ROOT / "31-cost-and-latency"))
from task_plan import PlannedTask, SQLiteTaskStore, review_plan
from cost import request_cost


def refresh(index, folder, paths):
    """Coalesce repeated paths. An absent file removes its stale chunks."""
    sources = set(paths)
    chunks = [
        chunk
        for name in sorted(sources)
        if (folder / name).is_file()
        for chunk in parse_file(folder / name, folder)
    ]
    index.upsert(chunks, replace_sources=sources)
    return len(chunks)


def debounce(events, quiet=5):
    """Trailing-edge timer for an ordered stream of (second, relative path)."""
    pending = {}
    for now, name in events:
        for path, deadline in list(pending.items()):
            if deadline <= now:
                yield deadline, path
                del pending[path]
        pending[name] = now + quiet
    for path, deadline in sorted(pending.items(), key=lambda item: item[1]):
        yield deadline, path


def record_usage(db, call_id, tokens):
    """A replayed receipt has the same ID. A real second call needs a new one."""
    cost = request_cost(total_input=tokens, cached_input=0, output=60)
    with sqlite3.connect(db) as conn:
        conn.execute(
            "CREATE TABLE IF NOT EXISTS usage(id TEXT PRIMARY KEY, micros INTEGER)"
        )
        inserted = conn.execute(
            "INSERT OR IGNORE INTO usage VALUES (?, ?)",
            (call_id, int(cost * 1_000_000)),
        ).rowcount
        return "new" if inserted else "duplicate"


def plan():
    return [
        PlannedTask("brief", "Find the quota check", "design", [], ["brief.md"]),
        PlannedTask(
            "page", "Show cited evidence", "implement", ["brief"], ["index.html"]
        ),
        PlannedTask(
            "style", "Style the source label", "implement", ["brief"], ["site.css"]
        ),
        PlannedTask("check", "Verify the page", "review", ["page", "style"], []),
    ]


def render(step, prior, folder, index):
    """Each worker sees its parents' results. No generated code is executed."""
    if step == "brief":
        matches = index.search("BillingService is_within_quota PLAN_LIMIT", "hybrid")
        record = next((r for r, _ in matches if r["name"] == "BillingService"), None)
        if record is None:
            raise ValueError("No cited billing class in the shortlist")
        rule = next(
            (s.strip() for s in record["content"].splitlines() if "return 0 <=" in s),
            None,
        )
        if rule is None:
            raise ValueError("No matching quota rule in the retrieved class")
        citation = f"{record['source']}:{record['start_line']}-{record['end_line']}"
        result = f"Seat quota · {citation} · {rule}"
        (folder / "brief.md").write_text(result)
        return result
    if step == "page":
        page = '<link rel="stylesheet" href="site.css"><h1>Billing</h1>'
        (folder / "index.html").write_text(
            page + f"<code>{escape(prior['brief'])}</code>"
        )
        return "index.html"
    if step == "style":
        if "billing.py:" not in prior["brief"]:
            raise ValueError("Missing source")
        (folder / "site.css").write_text("code { color: #11634e; }")
        return "site.css"
    page = (folder / prior["page"]).read_text()
    rule = escape((folder / "brief.md").read_text())
    if (
        rule not in page
        or prior["style"] not in page
        or not (folder / prior["style"]).stat().st_size
    ):
        raise ValueError("Missing evidence or stylesheet")
    return "Verified the quota rule, citation and stylesheet"


async def run_batch(store, project, folder, index, interrupt=False):
    async def worker(task):
        step = task["id"]
        if not store.claim_task(step):
            return
        prior = store.get_dep_results(step)
        try:
            output = await asyncio.to_thread(render, step, prior, folder, index)
        except (ValueError, OSError, RuntimeError) as error:
            print(f"  {step}: {error}")
            if store.fail_task(step, str(error)) == "failed":
                store.block_downstream(project, step)
            return
        # Artificial receipt for the same completed generation on replay.
        receipt = record_usage(
            store.db_path, f"{project}/{step}/call-1", 500 + len(prior) * 100
        )
        if interrupt and step == "page":
            print("  page: interruption after receipt, before completion")
            return
        store.complete_task(step, output)
        print(f"  {step}: {output} · receipt {receipt}")

    ready = store.get_ready_tasks(project)[:2]
    if not ready:
        return False
    print("Ready:", [row["id"] for row in ready])
    await asyncio.gather(*(worker(row) for row in ready))
    return True


async def demo(folder):
    model = TextEmbedding("sentence-transformers/all-MiniLM-L6-v2")
    index = LocalVectorStore("local", "portfolio", folder, model)
    for path in SAMPLE_REPO.glob("*.py"):
        (folder / path.name).write_bytes(path.read_bytes())
    brief = folder / "brief.md"
    brief.write_text("Draft portfolio")
    names = [p.name for p in folder.glob("*.py")] + [brief.name]
    print("Startup chunks:", refresh(index, folder, names))
    unchanged = [row for row in index.records if row["source"] != brief.name]

    tasks = review_plan(
        plan(), [("A", "Build a portfolio card for the seat quota rule")]
    )
    if not tasks:
        return
    store = SQLiteTaskStore(folder / "tasks.db")
    project = store.create_project("portfolio", "Cite the billing quota rule", tasks)
    await run_batch(store, project, folder, index)
    await run_batch(store, project, folder, index, interrupt=True)

    store = SQLiteTaskStore(store.db_path)
    print("Restart, recover:", store.recover_orphans(project))
    while await run_batch(store, project, folder, index):
        pass
    if any(status != "completed" for _, _, status, _ in store.status_report(project)):
        raise RuntimeError("Inspect failed or blocked tasks before publishing")
    with sqlite3.connect(store.db_path) as conn:
        calls, micros = conn.execute(
            "SELECT COUNT(*), SUM(micros) FROM usage"
        ).fetchone()
    print(f"Simulated usage: {calls} receipts, ${micros / 1e6:.6f}")
    assert calls == 4

    # Two simulated editor notifications. No sleep or real filesystem watcher.
    events = list(debounce([(0, brief.name), (3, brief.name)]))
    assert events == [(8, brief.name)]
    for second, path in events:
        count = refresh(index, folder, [path])
        print(f"t={second}s: {path}, {count} refreshed chunk")
    assert unchanged == [r for r in index.records if r["source"] != brief.name]
    assert [r["content"] for r in index.records if r["source"] == brief.name] == [
        brief.read_text()
    ]
    print("Unchanged code chunks:", len(unchanged), "· old draft removed")


if __name__ == "__main__":
    with TemporaryDirectory() as tmp:
        asyncio.run(demo(Path(tmp)))
