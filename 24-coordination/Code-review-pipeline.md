# Code review and API docs pipeline

[Coordination](README.md) · [Durable agents](../21-durable-agents/README.md) · [Agent safety](../29-agent-safety/README.md)

Two production systems share the same event-driven backbone: an agentic pull-request reviewer and a self-updating API documentation platform.

![Trace a change to the API](diagrams/24-coordination-project.png)

> [!question]- Which branch needs a public documentation update?
> Follow callers from format_currency to create_payment and POST /v1/payments. The internal report has no public route.

[Visual review](../Visual-Review.md#Project%2024%20%C2%B7%20Code%20review%20and%20API%20docs%20pipeline) · [Worked example](../Python.md#24-04)

```mermaid
flowchart LR
  GH[GitHub Webhook] --> ING[Ingestor + Postgres Dedupe]
  ING --> K[Kafka partitioned by PR]
  K --> ENR[AST / Call-Graph Enricher]
  ENR --> S3[S3 Artifacts + State]
  S3 --> EXE[Parallel DAG Executors]
  EXE --> VER[Deterministic Verify + Post PR]
```

## 1. Agentic code review pipeline

1. **Deduplicate and order.** GitHub webhooks are at-least-once. Persist a unique idempotency key `(repo_id, pr_id, commit_id)` in Postgres before acknowledging, then publish to Kafka partitioned by PR so later commits process in order and supersede stale reviews.
2. **Enrich selectively.** Parse the diff with AST/call-graph tooling. Fetch 1-level upstream callers and downstream callees only when function parameters, return types or exceptions change, then store diff and context artifacts in S3.
3. **Review disjoint subtrees in parallel.** Build a file-dependency DAG for the PR. Independent subtrees run concurrently; dependent chains run sequentially so context accumulates cleanly. Wrap code in XML tags (`<chunk_to_review>` vs `<chunk_as_reference>`) because Markdown `#` headings can confuse Python parsers.
4. **Verify before posting.** Check that every finding maps to a changed line and run a bounded syntax/linter check on suggested patches. Anchor style rules to repo-checked guidelines to prevent **convention poisoning** (for example, a `snake_case` PR drifting a `camelCase` codebase into wrong suggestions).

### Throughput units to verify before sizing

Check units before sizing the system. A sustained peak of 30 pull requests per second means 1,800 per minute. Six chunks per request and three calls per chunk require **540 model calls per second**. With a 120-second mean job duration, Little’s Law gives **3,600 concurrent jobs**. At four jobs per core, budget about 900 cores before headroom.

## 2. Self-updating API documentation

Reuse the same ingestor, queue and enricher after PR merge, prioritizing correctness over latency:

- **Find affected endpoints.** Walk upstream callers from changed functions to public API routes; skip commits that only touch internal scripts.
- **Build an enriched spec.** Combine AST-parsed comments (such as `@additional_doc_comment` overrides for deprecations or currency gotchas) with integration-test and fuzzed parameter runs to capture real error codes into one extended OpenAPI YAML spec per endpoint. That single source of truth can generate docs, SDKs, CLIs and MCP tools.
- **Generate minimal diffs, one way.** Pass the existing page plus the spec delta and require minimal edits so reviewers inspect small PRs, human-written prose stays intact and SEO does not churn. Verify error-code counts deterministically against the spec, optionally run a critic-refiner pass and leave merging to a human PR review. Avoid bidirectional doc-to-code sync.
