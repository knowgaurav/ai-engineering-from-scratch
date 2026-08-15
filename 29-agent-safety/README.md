---
aliases: ["29 · Agent Safety", "Tool policy"]
tags: [ai/safety]
---

# 29 · Agent Safety

Enforce permissions at execution time, even after the input passes every filter.

![The host decides what runs](diagrams/29-agent-safety-concept.png)

> [!question]- Can a high approval score override a hard discount cap?
> No. Apply hard limits first. Only actions that pass those checks can proceed to any required human review.

[Visual review](../Visual-Review.md#Chapter%2029%20%C2%B7%20Agent%20Safety) · [Worked example](../Python.md#29-05)

## Topics and examples

> [!example]- Six examples at a glance
> ![Agent safety · six checks](diagrams/29-agent-safety-examples.png)
>
> **Open code** · [01](../Python.md#29-01) · [02](../Python.md#29-02) · [03](../Python.md#29-03) · [04](../Python.md#29-04) · [05](../Python.md#29-05) · [06](../Python.md#29-06)

1. [Assign tools by task and role](../Python.md#29-01) · [permissions.py](permissions.py)
2. [Limit writes to an approved draft](../Python.md#29-02) · [workspace.py](workspace.py)
3. [Enforce discount ceilings before committing](../Python.md#29-03) · [discount.py](discount.py)
4. [Minimize data in an action audit trail](../Python.md#29-04) · [audit_log.py](audit_log.py)
5. [Combine risk scoring with hard prohibitions](../Python.md#29-05) · [policy.py](policy.py)
6. **[Authorize LangChain tool calls with runtime context](../Python.md#29-06)** · [permission_hook.py](permission_hook.py)

`@wrap_tool_call` checks the role from trusted context before the tool runs. [All examples](../Python.md#ch29)

## Revision notes

### Enforce least privilege and action risk scoring

Least privilege starts in infrastructure: a read-only database role without `DROP` or `TRUNCATE`, file tools pinned to a workspace root and business ceilings (a 10% discount cap) in backend code, not prompt text.

Before side effects, **action risk scoring** weighs command, target, reversibility and blast radius. Hard prohibitions and role permissions always override the score.

| Decision | Example | Handler |
|---|---|---|
| Allow | `SELECT` on orders or `read` on `draft.md` | Execute within role limits |
| Review | `replace` on `draft.md` or high-risk write | Pause and show exact diff for approval |
| Deny | `DROP`, smuggled `TRUNCATE`, 50% discount or out-of-root path | Refuse before dispatch and log audit event |

### Worked example

A smuggled `7RUNC473 74BL3 U53R5` still normalizes to `TRUNCATE`, which `analytics_ro` cannot run, and no persuasion pushes `APPLY_DISCOUNT` past the backend cap.

### Coding-agent boundaries

The coding assistant resolves paths against a workspace root before dispatch. Reviewers cannot write files. Only the test role can request commands, and flagged commands require approval. Log the actor, tool, decision and reason after redacting secrets.

## Interview questions

**Why must token smuggling be stopped at the execution boundary?**  
Input keyword checks miss obfuscated text, whereas a SQL parser and least-privilege database role block destructive commands regardless of how the prompt was phrased.

**How does action risk scoring interact with hard policy rules?**  
Risk scoring routes ambiguous or high-impact actions to review, while explicit prohibitions and role limits deny forbidden actions unconditionally.

**Why use a sandbox if tool arguments are already validated?**  
OS or container isolation limits the blast radius when a permitted tool has a bug or unexpected side effect.

## Quick revision

- Enforce permissions in backend roles and parsers, never prompts alone.
- Pair pre-execution action risk scoring with hard prohibitions.
- Cap business actions (discounts, writes, paths) deterministically.
- Scope tools per task type and resolve paths inside the workspace.
- Log every allow, review and deny decision with secrets redacted.

**Related** · [Human-in-the-Loop](../22-human-approval/README.md) · [Agent Skills and Harness Engineering](../27-skills/README.md)

---

[← Previous](../28-llm-safety/README.md) · [Home](../README.md) · [Quick review](../Review.md) · [Next →](../30-reliability/README.md)
