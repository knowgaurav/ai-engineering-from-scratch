---
aliases: ["AI Engineering", "Chapter index"]
tags: [ai/home]
---

<a id="readme-top"></a>

# AI Engineering from Scratch

![AI Engineering from Scratch](assets/banner.jpg)

## About

A hands-on, from-scratch guide to building modern AI systems in Python. Each chapter pairs concise engineering notes and visual architecture diagrams with runnable code examples—progressing from LLM fundamentals and hybrid RAG to durable multi-agent workflows, MCP integrations, guardrails, and production observability.

Default scripts run locally using scripted model replies with real LangChain and LangGraph execution, so you can trace tool calls, retrieval, memory, and control loops without needing an API key upfront.

### Start Here
- **[Setup & Running](Running.md)** — Install dependencies and run examples locally.
- **[Visual Review](Visual-Review.md)** — Diagram-driven walkthroughs and self-check questions across all chapters and projects.
- **[Revision Questions](Review.md)** — Concise interview and concept review notes.
- **[All Python Examples](Python.md)** — Complete code reference formatted for reading in GitHub or Obsidian.

![Curriculum Roadmap](assets/architecture-roadmap.svg)

## Quick Navigation · LangChain & LangGraph

Jump straight into key patterns—or start with [LangChain and LangGraph side by side](Python.md#19-06) to trace how a model calls tools, reads results, and terminates an agent loop.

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

## Using with Obsidian

This repository is structured as a ready-to-open **Obsidian vault** (`.obsidian/` config is included):

1. Clone the repository locally:
   ```bash
   git clone https://github.com/knowgaurav/ai-engineering-from-scratch.git
   ```
2. Open **Obsidian** → **Open folder as vault** → select the cloned `ai-engineering-from-scratch` folder.
3. Start from `README.md` (chapter index), `Visual-Review.md` (interactive diagram Q&A), `Review.md` (revision questions), or `Python.md` (all runnable examples in one searchable note).
4. Use **Graph View**, **Quick Switcher** (`Cmd/Ctrl + O`), and **Backlinks** to navigate across chapters, projects, and diagrams seamlessly.

<p align="right">(<a href="#readme-top">back to top</a>)</p>

## License

Distributed under the MIT License. See [`LICENSE`](LICENSE) for more information.

<p align="right">(<a href="#readme-top">back to top</a>)</p>

## Contact

Gaurav Singh - [@knowgaurav01](https://twitter.com/knowgaurav01) - knowgaurav01@gmail.com

Project Link: [https://github.com/knowgaurav/ai-engineering-from-scratch](https://github.com/knowgaurav/ai-engineering-from-scratch)

<p align="right">(<a href="#readme-top">back to top</a>)</p>
