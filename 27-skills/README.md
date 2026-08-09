---
aliases: ["27 · Agent Skills and Harness Engineering", "SKILL.md", "LangChain coding agent"]
tags: [ai/mcp]
---

# 27 · Agent Skills and Harness Engineering

A tool performs an operation. A **skill** packages a repeatable workflow in `SKILL.md` with optional scripts, templates and resources. The **harness** manages configuration, context, sessions, tools and permissions around the model.

![Load only the relevant skill](diagrams/27-skills-concept.png)

> [!question]- Can a skill grant permission to run one of its scripts?
> No. The host controls permissions. Loading a skill supplies task instructions, and its referenced files can be read separately when needed.

[Visual review](../Visual-Review.md#Chapter%2027%20%C2%B7%20Agent%20Skills%20and%20Harness%20Engineering) · [Worked example](../Python.md#27-02)

## Topics and examples

> [!example]- Six examples at a glance
> ![Harness · six responsibilities](diagrams/27-skills-examples.png)
>
> **Open code** · [01](../Python.md#27-01) · [02](../Python.md#27-02) · [03](../Python.md#27-03) · [04](../Python.md#27-04) · [05](../Python.md#27-05) · [06](../Python.md#27-06)

1. [Configure retrieval and switch sessions](../Python.md#27-01) · [code_harness.py](code_harness.py)
2. [Discover and load skills on demand](../Python.md#27-02) · [skills.py](skills.py)
3. [Reject duplicate skills during discovery](../Python.md#27-03) · [skill_validation.py](skill_validation.py)
4. [Replace moved symbols and remove deleted chunks](../Python.md#27-04) · [freshness.py](freshness.py)
5. [Recover a multi-step portfolio build](../Python.md#27-05) · [portfolio.py](portfolio.py)
6. **[Resume a LangChain coding agent from LangGraph SQLite](../Python.md#27-06)** · [coding_agent.py](coding_agent.py)

Load a skill, retrieve evidence and resume approval from SQLite. Try `--reject` and `--mismatch`. [All examples](../Python.md#ch27)

## Revision notes

### Modular harness architecture

```mermaid
flowchart LR
  CLI[CLI / REPL] --> Orch[Agent Orchestrator]
  Orch --> Tools[Tools / Skills / MCP]
  Tools --> Ctx[Context: Indexers & Retrievers]
  Orch --> Mem[SQLite Sessions / Tasks]
  Orch --> LLM[LLM Factory]
  Cfg[config.yaml + .env] -.-> LLM & Ctx
```

- **Factories & `.assistant/` state.** Factories (`llm`, `indexers`, `retrievers`) read `config.yaml` while `.env` holds secrets. Keep project state under `.assistant/` (`skills/`, `memory/`, `chromadb/`, `tasks.db`).
- **Sessions.** SQLite preserves separate threads for `/session`, `/new_session` and `/switch`. The host enforces [tool boundaries](../29-agent-safety/README.md).

### Three-tier progressive skill disclosure

Ten 5,000-token skills would consume 50,000 tokens before the first question. Load them progressively.

1. **Metadata**. Scan `.assistant/skills/*/SKILL.md`. Validate the name, description and usage hints in YAML. Reject duplicates. Inject short summaries at startup.
2. **Instructions**. `load_skill(name)` returns the selected body and file list. For unknown skills, return the valid names.
3. **Supporting files**. Read only referenced scripts and templates within that skill’s directory.

Keep permissions in the host. A skill describes a task and cannot grant access.

### From a question to a project

A search skill can feed a review skill. Route greetings directly, retrieve code for debugging, and plan multi-file builds. [Follow a portfolio build](Portfolio.md) through a crash, a duplicate receipt and an index refresh.

## Interview questions

**Why disclose skills in three tiers instead of loading every `SKILL.md` upfront?**  
Metadata helps choose a skill. Detailed instructions consume tokens only after selection.

**Why was disabling one file tool insufficient?**  
Another tool could still perform the same operation. Apply permission checks across every tool that can affect that file.

**What security risk do third-party skills introduce?**  
Untrusted `SKILL.md` files can inject malicious instructions—audit external skills and enforce host-side permissions.

## Quick revision

- Isolate harness layers behind factories and consolidate project state under `.assistant/`.
- Disclose skills progressively: L1 metadata → L2 `load_skill` → L3 support scripts.
- Return clear recovery messages listing valid skills on unknown-skill requests.
- Audit third-party skills and never rely on shell substring denylists.

**Related** · [Short-Term Memory](../17-short-term-memory/README.md) · [Model Context Protocol (MCP)](../25-mcp/README.md) · [Agent Safety](../29-agent-safety/README.md)

---

[← Previous](../26-mcp-integrations/README.md) · [Home](../README.md) · [Quick review](../Review.md) · [Next →](../28-llm-safety/README.md)
