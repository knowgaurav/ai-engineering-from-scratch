---
aliases: ["AI Engineering", "Chapter index"]
tags: [ai/home]
---

# AI Engineering

![AI Engineering from Scratch](assets/banner.jpg)

**10 parts · 33 chapters · 198 Python examples**

![Curriculum Roadmap](assets/architecture-roadmap.svg)

[**Visual review**](Visual-Review.md) · 33 chapters and 7 projects. Tap a question to reveal its answer.

Start with [LangChain and LangGraph side by side](Python.md#19-06). Both agents look up `PLAN_LIMIT` in the same sample project. Follow the messages to see when the model calls a tool, how the result gets back and what ends the loop.

For a short revision session, try [33 interview questions](Review.md). For the full outline, open the [curriculum](PLAN.md). Below, each chapter title opens the notes and the adjacent link opens its framework example. All six examples per chapter are readable in [Obsidian](Python.md).

## LangChain and LangGraph

[Set up Python](Running.md) or read the code directly. Default runs use scripted model replies with real framework execution. The [coding assistant](Python.md#27-06) combines retrieval, skill loading, approval and recovery.

| What to revise | Follow the code |
|---|---|
| How does a model request an action? | [Chat model](Python.md#01-06) · [Typed tools](Python.md#04-06) · [Parallel calls](Python.md#05-06) |
| How does a tool find evidence? | [Retriever tool](Python.md#06-06) · [Chroma and Qdrant](Python.md#08-06) · [Hybrid search](Python.md#10-06) |
| How do you check the result? | [Retrieval metrics](Python.md#13-06) · [Evidence checks](Python.md#14-06) · [Agent outcomes](Python.md#15-06) |
| Which facts survive a restart? | [Context hook](Python.md#16-06) · [Summaries](Python.md#17-06) · [User memory](Python.md#18-06) |
| Who controls the next action? | [Agent and graph](Python.md#19-06) · [Restart](Python.md#21-06) · [Human approval](Python.md#22-06) |
| How do workers share results? | [Specialist agents](Python.md#23-06) · [Parallel workers](Python.md#24-06) · [MCP tools](Python.md#26-06) |
| How do you keep a run bounded? | [Permissions](Python.md#29-06) · [Retries](Python.md#30-06) · [Tracing](Python.md#32-06) · [Loop guards](Python.md#33-06) |

**Projects** · [Coding assistant and portfolio build](27-skills/Portfolio.md) · [Fact-checker](03-structured-output/Fact-checker.md) · [10M documents](06-rag/Production-RAG.md) · [Paper to code](20-agent-patterns/Paper-to-code.md) · [Incident triage](23-multi-agent/Incident-triage.md)

## Part 1 · LLM Fundamentals and Prompt Engineering

- [01 · Understanding LLMs](01-llms/README.md) · [Chat models](Python.md#01-06)
- [02 · Prompt Engineering](02-prompting/README.md) · [Prompt templates](Python.md#02-06)
- [03 · Structured Outputs and Reliability](03-structured-output/README.md) · [Structured output](Python.md#03-06)

## Part 2 · Tool Calling and Function Execution

- [04 · Function Calling](04-function-calling/README.md) · [Typed tools](Python.md#04-06)
- [05 · Advanced Tool Calling](05-tool-orchestration/README.md) · [Parallel tools](Python.md#05-06)

## Part 3 · Retrieval-Augmented Generation

- [06 · RAG Fundamentals](06-rag/README.md) · [Retriever tools](Python.md#06-06)
- [07 · Chunking Strategies](07-chunking/README.md) · [Python splitting](Python.md#07-06)
- [08 · Vector Databases and Search](08-vector-search/README.md) · [Vector stores](Python.md#08-06)
- [09 · Lexical Retrieval](09-lexical-search/README.md) · [BM25 retriever](Python.md#09-06)
- [10 · Hybrid Search and Ranking](10-hybrid-search/README.md) · [Parallel retrieval](Python.md#10-06)
- [11 · Advanced RAG Architectures](11-rag-architectures/README.md) · [Corrective RAG](Python.md#11-06)
- [12 · Query and Retrieval Optimization](12-retrieval-optimization/README.md) · [Query routing](Python.md#12-06)

## Part 4 · Evaluation and Experimentation

- [13 · Retrieval Evaluation](13-retrieval-metrics/README.md) · [Batch evaluation](Python.md#13-06)
- [14 · RAG Evaluation](14-rag-evaluation/README.md) · [Evidence checks](Python.md#14-06)
- [15 · LLM and Agent Evaluation](15-agent-evaluation/README.md) · [Agent grading](Python.md#15-06)

## Part 5 · Context Engineering and Memory

- [16 · Context Engineering](16-context/README.md) · [Context hooks](Python.md#16-06)
- [17 · Short-Term Memory](17-short-term-memory/README.md) · [Summarization](Python.md#17-06)
- [18 · Long-Term Memory](18-long-term-memory/README.md) · [User memory](Python.md#18-06)

## Part 6 · Building AI Agents

- [19 · Agent Fundamentals](19-agents/README.md) · [Agent loops](Python.md#19-06)
- [20 · Agentic Design Patterns](20-agent-patterns/README.md) · [Reflection](Python.md#20-06)
- [21 · Long-Running Agents](21-durable-agents/README.md) · [Durable workflows](Python.md#21-06)
- [22 · Human-in-the-Loop](22-human-approval/README.md) · [Approval middleware](Python.md#22-06)

## Part 7 · Multi-Agent Systems

- [23 · Multi-Agent Architectures](23-multi-agent/README.md) · [Specialist agents](Python.md#23-06)
- [24 · Multi-Agent Coordination](24-coordination/README.md) · [Parallel workers](Python.md#24-06)

## Part 8 · MCP, Skills, and Agent Harnesses

- [25 · Model Context Protocol (MCP)](25-mcp/README.md) · [Tool discovery](Python.md#25-06)
- [26 · Building MCP Integrations](26-mcp-integrations/README.md) · [Async MCP](Python.md#26-06)
- [27 · Agent Skills and Harness Engineering](27-skills/README.md) · [Coding assistant](Python.md#27-06)

## Part 9 · AI Safety and Guardrails

- [28 · LLM Safety](28-llm-safety/README.md) · [PII middleware](Python.md#28-06)
- [29 · Agent Safety](29-agent-safety/README.md) · [Tool permissions](Python.md#29-06)

## Part 10 · Production AI Engineering

- [30 · Reliability and Fault Tolerance](30-reliability/README.md) · [Retry policies](Python.md#30-06)
- [31 · Performance and Cost Optimization](31-cost-and-latency/README.md) · [Token accounting](Python.md#31-06)
- [32 · Observability and Monitoring](32-observability/README.md) · [Event tracing](Python.md#32-06)
- [33 · Production Gotchas](33-production-gotchas/README.md) · [Loop limits](Python.md#33-06)
