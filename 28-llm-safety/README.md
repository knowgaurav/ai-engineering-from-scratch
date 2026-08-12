---
aliases: ["28 · LLM Safety", "Redaction", "Guardrails"]
tags: [ai/safety]
---

# 28 · LLM Safety

A direct instruction conflict comes from the user. An indirect one arrives inside retrieved text or a tool result. Any of that text may try to override instructions, smuggle commands, extract hidden prompts or carry PII the model should never see.

![Protect both sides of the model](diagrams/28-llm-safety-concept.png)

> [!question]- Why scan tool results if the original request passed?
> A tool can bring in fresh personal data or untrusted instructions. Filter that content before the model sees it and check the reply before release.

[Visual review](../Visual-Review.md#Chapter%2028%20%C2%B7%20LLM%20Safety) · [Worked example](../Python.md#28-05)

## Topics and examples

> [!example]- Six examples at a glance
> ![LLM safety · six checks](diagrams/28-llm-safety-examples.png)
>
> **Open code** · [01](../Python.md#28-01) · [02](../Python.md#28-02) · [03](../Python.md#28-03) · [04](../Python.md#28-04) · [05](../Python.md#28-05) · [06](../Python.md#28-06)

1. [Check untrusted inputs and prompt hygiene](../Python.md#28-01) · [adversarial_checks.py](adversarial_checks.py)
2. [Keep document text separate from host permissions](../Python.md#28-02) · [boundaries.py](boundaries.py)
3. [Compare field masking and redaction by channel](../Python.md#28-03) · [pii.py](pii.py)
4. [Count missed and excessive redactions](../Python.md#28-04) · [regression.py](regression.py)
5. [Trace the full input and output guardrail chain](../Python.md#28-05) · [redact.py](redact.py)
6. **[Redact LangChain inputs and outputs with PIIMiddleware](../Python.md#28-06)** · [privacy_agent.py](privacy_agent.py)

`PIIMiddleware` redacts both the submitted address and the generated reply. [All examples](../Python.md#ch28)

## Revision notes

### Guardrails as an ordered pipeline

Run the checks in a fixed order.

```mermaid
flowchart LR
  A["before_agent: content filter"] -->|banned intent| E["end: refusal"]
  A --> B["PII rules: input + tool results"]
  B --> C["before_model: redaction audit"]
  C --> M["model"]
  M --> D["PII rules: output"]
  D --> J["after_agent: safety judge"]
```

**Deterministic rules** (regex, keywords) are cheap and predictable; **model-based rules** (an LLM judge) catch meaning but cost a call and can be wrong. Use both.

| PII strategy | Effect | Example |
|---|---|---|
| `redact` | `[REDACTED_EMAIL]` | emails, passwords in tool results |
| `mask` | keep last 4 | `****-****-****-1111` |
| `hash` | stable digest, still joinable | customer IDs |
| `block` | raise `PIIDetectionError` | `sk-…` API keys |

### Worked example

Probe four checkpoints. Block a prohibited request, redact refund details, reject an API key and replace an unsafe reply. The regression example misses one phone number.

### Why input filters alone fail

Regex can miss instructions inside retrieved reports. Delimit untrusted text and enforce [permissions](../29-agent-safety/README.md) outside the model.

## Interview questions

**Why order guardrails as before_agent → PII → model → judge?**  
Cheap deterministic checks stop obvious cases early; redaction must happen before the model sees data; the expensive judge only reviews final output.

**When do you mask or hash instead of redact?**  
When downstream steps still need part of the value: masking keeps last-4 for support, hashing keeps a joinable ID without exposing it.

**Why measure excessive as well as missed redactions?**  
Over-redaction breaks legitimate answers; a regression set catches both directions when rules change.

## Quick revision

- Run cheap deterministic checks first and an LLM judge last.
- Pick redact, mask, hash or block per PII type; scan tool results too.
- Audit the model payload so raw secrets never leave.
- Expect regex filters to miss crafty phrasing and smuggling.

**Related** · [Structured Outputs and Reliability](../03-structured-output/README.md) · [Human-in-the-Loop](../22-human-approval/README.md) · [Agent Safety](../29-agent-safety/README.md)

---

[← Previous](../27-skills/README.md) · [Home](../README.md) · [Quick review](../Review.md) · [Next →](../29-agent-safety/README.md)
