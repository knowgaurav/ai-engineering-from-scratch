---
aliases: ["Coding assistant project", "Incremental reindexing"]
tags: [ai/agents, ai/revision]
---

# A coding assistant that resumes a portfolio build

[Chapter 27](README.md) · [Read the Python](../Python.md#27-05) · [Run locally](../Running.md)

Build a page and its stylesheet from a shared design brief. If the page worker stops after writing HTML, the scheduler must recover its work without rerunning the stylesheet task or counting a receipt twice.

![Recover only unfinished work](diagrams/27-skills-project.png)

> [!question]- A receipt is replayed during recovery. Should spend increase?
> Count each provider call ID once. A replayed receipt has the original ID. A new model call needs a new one.

[Visual review](../Visual-Review.md#Project%2027%20%C2%B7%20A%20coding%20assistant%20that%20resumes%20a%20portfolio%20build) · [Worked example](../Python.md#27-05)

## Verify the seat limit before building

Run `python 27-skills/coding_agent.py`. The [LangChain agent](../Python.md#27-06) reads a quota skill, searches the project and pauses before `save_note`. LangGraph checkpoints the pending action in SQLite. A new connection resumes it with the same thread ID.

```mermaid
flowchart LR
  A[Load skill] --> B[Search code]
  B --> C[Checkpoint pending write]
  C --> D{Approved?}
  D -->|No| E[Skip write]
  D -->|Yes| F{Matches evidence?}
  F -->|No| E
  F -->|Yes| G[Write temporary note]
```

Use `--reject` to refuse the action or `--mismatch` to approve an incorrect value. Neither writes a note. Approval authorizes the action. The tool independently checks the number against `billing.py`.

## Follow one request

Run `python 27-skills/portfolio.py`. This example builds a portfolio card about the seat quota rule. It uses local MiniLM, BM25, SQLite and temporary files. The plan, approval, editor events and usage receipts are scripted. No site is published.

```mermaid
flowchart TD
    A["Approve four tasks"] --> B["Brief from billing.py"]
    B --> C["Page writes HTML"]
    B --> D["Style writes CSS"]
    C --> E["Stop after receipt"]
    E --> F["Recover page only"]
    D --> G["Check citation and CSS"]
    F --> G
    G --> H["Refresh brief.md"]
```

1. **Retrieve.** Look up `BillingService.is_within_quota`. The brief preserves the exact rule and its enclosing class’s source span. This gives downstream workers evidence without copying the whole conversation.
2. **Schedule.** Page and style both need the brief. An atomic change from `pending` to `in_progress` claims each task. The checker waits for both results. See [the task store](../21-durable-agents/README.md).
3. **Recover.** The page worker stops after its usage receipt, before marking completion. Reopening SQLite recovers only that task. Rewriting identical HTML is safe. A unique call ID prevents counting the same receipt twice. A fresh model request needs a new ID, even if it retries the same task.
4. **Check.** The verifier reads the HTML and stylesheet. It checks the escaped rule and citation, the stylesheet reference and a nonempty CSS file. The run should report four unique receipts.

## When should the index change?

At startup, check the stored index. Support manual `/reindex`, a file watcher and a post-plan refresh for wider dependency changes. A nonempty index can still be stale.

The [local example](portfolio.py) models saves at seconds 0 and 3. With five seconds of quiet, the timer moves from second 5 to **second 8**. Replace the draft’s old chunks by source path, including obsolete IDs. Inspect the final counts of one refreshed brief and seven unchanged code chunks. An unchanged query result alone would not prove that the old chunks were removed.

[Coordination](../24-coordination/README.md) · [Cost calculation](../31-cost-and-latency/README.md) · [Stopping conditions](../33-production-gotchas/README.md)
