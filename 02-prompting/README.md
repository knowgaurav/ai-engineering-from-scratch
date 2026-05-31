---
aliases: ["02 · Prompt Engineering", "Prompt trials"]
tags: [ai/llms]
---

# 02 · Prompt Engineering

**Where did the extra eight correct answers come from?** Five problems ran eight times each. The direct prompt and a stepwise prompt tied on grid navigation, family relations, scheduling and a truth puzzle. Every difference came from inventory tracking.

![Track the inventory after edits](diagrams/02-prompting-concept.png)

> [!question]- Why does apple survive even though the first edit removes it?
> The second edit brings apple back in a different slot. Grade the final set, since the text of the edits mentions every item.

[Visual review](../Visual-Review.md#Chapter%2002%20%C2%B7%20Prompt%20Engineering) · [Worked example](../Python.md#02-03)

## Topics and examples

> [!example]- Six examples at a glance
> ![Prompts · six experiments](diagrams/02-prompting-examples.png)
>
> **Open code** · [01](../Python.md#02-01) · [02](../Python.md#02-02) · [03](../Python.md#02-03) · [04](../Python.md#02-04) · [05](../Python.md#02-05) · [06](../Python.md#02-06)

1. [Build system, user and assistant messages](../Python.md#02-01) · [roles.py](roles.py)
2. [Replace implicit expectations with a response contract](../Python.md#02-02) · [constraints.py](constraints.py)
3. [Track state changes and grade the final set](../Python.md#02-03) · [inventory.py](inventory.py)
4. [Normalize answers before majority voting](../Python.md#02-04) · [voting.py](voting.py)
5. [Benchmark direct, zero-shot and few-shot prompts](../Python.md#02-05) · [prompt_trials.py](prompt_trials.py)
6. **[Compose a LangChain prompt with message history](../Python.md#02-06)** · [prompt_chain.py](prompt_chain.py)

`MessagesPlaceholder` inserts examples before the current question. The parser extracts the final string. [All examples](../Python.md#ch02)

## Revision notes

| Sample results | Direct | Stepwise |
|---|---:|---:|
| Inventory | 0/8 | 8/8 |
| Other four problems | 32/32 | 32/32 |
| Mean latency | 3.8 s | 6.3 s |

### Trace the changing state

The box starts with apple, banana and carrot. Replace apple with date. Replace carrot with apple. Replace banana with eggplant. Remove date. The survivors are **apple and eggplant**. An exact set comparison catches a missing item. Searching the entire explanation for a correct substring can wrongly reward an answer that later contradicts it.

### Two runs, two decisions

The offline example compares three prompts across five questions. In sample A, direct, zero-shot chain-of-thought and few-shot prompts all score 5/5 at 213, 1,242 and 2,010 tokens. In sample B, direct prompting scores 4/5. Compare cost per correct answer within each sample. Repeating one puzzle cannot establish generalization.

### Write the contract

Set durable constraints in the system message, supply inputs as user messages and demonstrate edge cases with assistant replies. For code review, request one fix per issue and a clean-file response. Pair “don’t guess” with “ask for the missing city”.

With zero-shot prompting, give the task without examples. Few-shot prompting adds demonstrations. A chain-of-thought prompt asks for intermediate reasoning. Check the final result independently.

Use few-shot examples when format or boundaries need demonstration. For self-consistency, vote on final values from independent calls. Move branching workflows into code if prose instructions keep skipping steps. Version templates and rerun evaluations after model changes.

## Interview questions

**How do you pick examples?**  
Include a typical case and a boundary case that distinguishes similar labels.

**Why can a majority vote fail?**  
Samples from the same model may repeat the same misconception.

**What should a prompt experiment measure?**  
Task accuracy, format failures and the added cost per successful answer.

## Quick revision

- State the output contract.
- Use boundary examples.
- Version prompts alongside evaluation cases.

**Related** · [Understanding LLMs](../01-llms/README.md) · [LLM and Agent Evaluation](../15-agent-evaluation/README.md)

---

[← Previous](../01-llms/README.md) · [Home](../README.md) · [Quick review](../Review.md) · [Next →](../03-structured-output/README.md)
