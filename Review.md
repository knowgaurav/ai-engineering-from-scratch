---
aliases: ["Quick review", "Interview recap"]
tags: [ai/review]
---

# Quick review

[**Visual review**](Visual-Review.md) · 33 chapters and 7 projects. Tap a question to reveal its answer.

[Chapter index](README.md) · Answer from memory, then check the explanation. Select **Example** to inspect the relevant Python code.

## LLM Fundamentals and Prompt Engineering

- [01 · Does a lower temperature make an answer correct?](01-llms/README.md)  
  No. Lower temperature concentrates probability on likely tokens. A confident factual error can become more repeatable. [Example](Python.md#01-02)
- [02 · How do you pick examples?](02-prompting/README.md)  
  Use a typical input and a boundary case where two labels could fit. Measure accuracy and added tokens on held-out examples. [Example](Python.md#02-05)
- [03 · Why use a strict schema?](03-structured-output/README.md)  
  A schema catches missing or mistyped fields. Check relationships too, such as whether a three-day trip has three daily plans. [Example](Python.md#03-01)

## Tool Calling and Function Execution

- [04 · Why keep the call ID?](04-function-calling/README.md)  
  The ID pairs each result with its request even when two calls to the same tool finish out of order. [Example](Python.md#04-04)
- [05 · When does parallelism reduce latency?](05-tool-orchestration/README.md)  
  Run independent calls together when capacity allows. Time approaches the slowest call. Wait for prerequisites before dependent work. [Example](Python.md#05-02)

## Retrieval-Augmented Generation

- [06 · When is RAG useful?](06-rag/README.md)  
  Retrieve when the answer depends on private or changing evidence. Cite the source span and abstain when retrieval misses it. [Example](Python.md#06-04)
- [07 · Does the vector DB store the AST?](07-chunking/README.md)  
  Usually no. Parse the tree to extract complete definitions. Index the text, embedding, qualified name and source span. [Example](Python.md#07-04)
- [08 · How do you know if approximate vector search misses good matches?](08-vector-search/README.md)  
  Compare the top k against exact search on the same filtered corpus. Four matches in the top five give 80% recall. [Example](Python.md#08-02)
- [09 · When does BM25 beat dense search, and when does it fail?](09-lexical-search/README.md)  
  Rare exact terms rank strongly. A paraphrase with no shared terms can score zero even for the correct document. [Example](Python.md#09-05)
- [10 · Why can't you add raw BM25 and cosine scores directly?](10-hybrid-search/README.md)  
  BM25 and cosine have different scales. Normalize before weighting, or use reciprocal rank fusion to combine positions. [Example](Python.md#10-01)
- [11 · How do RAPTOR, Vectorless PageIndex, Hybrid and GraphRAG differ?](11-rag-architectures/README.md)  
  RAPTOR indexes a summary tree. PageIndex navigates a document outline. Hybrid search fuses rankings. GraphRAG follows relationships. [Example](Python.md#11-02)
- [12 · When does HyDE hurt retrieval, and how should mixed queries be routed?](12-retrieval-optimization/README.md)  
  A hypothetical answer can invent private symbols. Route exact names to lexical search and descriptive clauses to dense search, then merge. [Example](Python.md#12-01)

## Evaluation and Experimentation

- [13 · Eval metrics look great, yet production RAG fails—what do you do?](13-retrieval-metrics/README.md)  
  Add failed queries to the evaluation set. Inspect missing evidence per query and measure changes in both recall and rank. [Example](Python.md#13-05)
- [14 · Why did chunk size beat switching embeddings in Hybrid RAG?](14-rag-evaluation/README.md)  
  Larger chunks kept more definitions intact. In this comparison, increasing the chunk size raised recall by 0.355. Changing encoders moved it by under 0.03. [Example](Python.md#14-05)
- [15 · How does an eval differ from a guardrail?](15-agent-evaluation/README.md)  
  An evaluation measures failures. A runtime guardrail can prevent an unauthorized discount before the transaction commits. [Example](Python.md#15-04)

## Context Engineering and Memory

- [16 · Why can more context reduce quality, and how do you counter Lost in the Middle?](16-context/README.md)  
  Extra passages compete with relevant facts. Vary evidence position at fixed length, remove duplicates and keep key evidence close to the query. [Example](Python.md#16-02)
- [17 · Is persisted SQLite history automatically long-term memory?](17-short-term-memory/README.md)  
  No. SQLite can restore a single thread after restart. A durable preference shared across threads has a different scope. [Example](Python.md#17-02)
- [18 · How do `SqliteSaver` and `SqliteStore` differ, and how do you guard LTM writes?](18-long-term-memory/README.md)  
  `SqliteSaver` restores thread checkpoints. `SqliteStore` holds facts by namespace and key. Validate ownership, revision and intent before updates. [Example](Python.md#18-01)

## Building AI Agents

- [19 · What makes this more than a tool call?](19-agents/README.md)  
  The next action depends on the last observation. A missing symbol might trigger a wider search, while a verified match ends the loop. [Example](Python.md#19-02)
- [20 · When should you replan?](20-agent-patterns/README.md)  
  Replan when an observation invalidates a prerequisite or repeated attempts stop making progress. Retain verified outputs. [Example](Python.md#20-04)
- [21 · What belongs in a durable task checkpoint?](21-durable-agents/README.md)  
  Persist dependencies, approval, task status, attempts, outputs and operation IDs. Recover unfinished work and deduplicate external effects. [Example](Python.md#21-04)
- [22 · Why does HITL need a checkpointer when guardrails don't?](22-human-approval/README.md)  
  A human decision may arrive after the process exits. Reload the checkpoint by thread ID and revalidate the proposed action before resuming. [Example](Python.md#22-02)

## Multi-Agent Systems

- [23 · Why isolate specialist contexts?](23-multi-agent/README.md)  
  Give each worker only its relevant evidence and permissions. Pass a structured result to the owner to limit interference and duplicated context. [Example](Python.md#23-01)
- [24 · How do you stop stale comments when a new PR commit arrives?](24-coordination/README.md)  
  Deduplicate repeated events, track the newest revision per pull request and recheck it just before posting. [Example](Python.md#24-03)

## MCP, Skills, and Agent Harnesses

- [25 · How does MCP differ from Python tool functions, and what changes when attaching MCP tools?](25-mcp/README.md)  
  MCP standardizes discovery and invocation across processes. The host connects to servers, resolves tool names and checks permissions before dispatch. [Example](Python.md#25-01)
- [26 · Why must a `stdio` MCP server log to `stderr`, and why pair Playwright with call limits?](26-mcp-integrations/README.md)  
  Standard output carries protocol messages. A stray print can break parsing. Separate limits bound both model turns and repeated browser actions. [Example](Python.md#26-05)
- [27 · When do two saves trigger just one index refresh?](27-skills/README.md)  
  With five seconds of quiet, saves at seconds 0 and 3 refresh at second 8. Replace old chunks by source path. [Example](Python.md#27-05)

## AI Safety and Guardrails

- [28 · Why order guardrails as content filter → PII → model → judge?](28-llm-safety/README.md)  
  Cheap input checks reject obvious violations. Redact private data before inference and reserve expensive judgment for ambiguous outputs. [Example](Python.md#28-05)
- [29 · Why must token smuggling be stopped at the execution boundary?](29-agent-safety/README.md)  
  A filter can miss an instruction. Validate the actual operation, authorized resource and budget immediately before the tool acts. [Example](Python.md#29-05)

## Production AI Engineering

- [30 · How does a circuit breaker recover?](30-reliability/README.md)  
  After cooldown, allow a limited half-open probe. Success restores traffic. A failed probe reopens the circuit. [Example](Python.md#30-03)
- [31 · What does a cold prefix write cost across ten requests?](31-cost-and-latency/README.md)  
  The first request costs \$0.378. Nine cache hits add \$0.297, giving \$0.675 in total against \$3.030 uncached. [Example](Python.md#31-05)
- [32 · Which three tags are essential for LLM cost attribution?](32-observability/README.md)  
  Track `user_id`, `feature_name` and `step`. Join usage to a unique call ID so a retry can be distinguished from a duplicate receipt. [Example](Python.md#32-03)
- [33 · Why separate what a negotiation agent says from what it commits?](33-production-gotchas/README.md)  
  A fluent promise can exceed the permitted discount. Check the offer against the current limit in the transaction and stop at the walkaway point. [Example](Python.md#33-05)
