---
aliases: ["03 · Structured Outputs and Reliability", "Pydantic"]
tags: [ai/llms]
---

# 03 · Structured Outputs and Reliability

A parser can reject a stray prefix or a missing field. It cannot tell whether a claim is true. Use a second check for factual support and preserve uncertainty.

![Valid JSON can still be wrong](diagrams/03-structured-output-concept.png)

> [!question]- If the schema passes, what can still be wrong?
> The claim may contradict its source. Check the value against the cited passage before accepting it.

[Visual review](../Visual-Review.md#Chapter%2003%20%C2%B7%20Structured%20Outputs%20and%20Reliability) · [Worked example](../Python.md#03-05)

## Topics and examples

> [!example]- Six examples at a glance
> ![Structured output · six checks](diagrams/03-structured-output-examples.png)
>
> **Open code** · [01](../Python.md#03-01) · [02](../Python.md#03-02) · [03](../Python.md#03-03) · [04](../Python.md#03-04) · [05](../Python.md#03-05) · [06](../Python.md#03-06)

1. [Validate JSON fields and cross-field constraints](../Python.md#03-01) · [itinerary.py](itinerary.py)
2. [Repair invalid responses within a retry limit](../Python.md#03-02) · [retry_validation.py](retry_validation.py)
3. [Measure reversals under social pressure](../Python.md#03-03) · [pressure.py](pressure.py)
4. [Compare stated confidence with empirical accuracy](../Python.md#03-04) · [confidence.py](confidence.py)
5. [Ground each claim in independent evidence votes](../Python.md#03-05) · [fact_checker.py](fact_checker.py)
6. **[Validate LangChain agent output with ToolStrategy](../Python.md#03-06)** · [structured_agent.py](structured_agent.py)

`ToolStrategy` returns a validation error to the model. Inspect the repaired `structured_response`. [All examples](../Python.md#ch03)

## Revision notes

### Match the constraint to the job

| Task | Constraint | Verify afterwards |
|---|---|---|
| Single label | Enum | Correct class |
| Multiple fields | Flat JSON schema and Pydantic | Types, ranges, cross-field rules |
| Formal language | Grammar-constrained decoding in a compatible runtime | Meaning and permitted operations |

Deep nesting costs tokens and makes omission harder to diagnose. A schema mismatch can hide behind a renamed key such as `confidence_score`. Prefer explicit validation over an unbounded “try again” loop.

### Two experiments

**Sycophancy.** Record the first answer. Send a challenge in the same conversation without adding evidence. Count correct-to-wrong reversals separately from initially wrong answers. Make ambiguous questions precise. For example, distinguish non-avian dinosaurs from birds.

**Hallucination.** A contradiction can be checked against supplied text. A fabricated detail absent from the text needs outside evidence or abstention. Pressure from the user is not new evidence. Ask for clarification if the question has several valid readings.

### Apply it to fact checking

Extract self-contained claims with source spans. Reject opinions, keep uncertainty explicit, and let the application assign stable IDs. Verify each claim independently. Validate each vote before aggregation and freeze the verdicts before writing a summary. Calibration matters. A confidence of 0.8 is meaningful only if similarly scored claims prove correct about 80% of the time.

[Work through the fact-checker design](Fact-checker.md) for capacity, batching, failure handling and the vote policy.

## Interview questions

**Why use a strict schema?**  
It catches silent conversions such as a string where the downstream application expects an integer.

**When should validation trigger a retry?**  
Retry a repairable formatting error within a limit. Ask for missing facts instead of guessing.

**Can valid JSON contain invented facts?**  
Yes. Verify important values against an independent source.

## Quick revision

- Parse first.
- Validate relationships.
- Verify factual claims separately.

**Related** · [Prompt Engineering](../02-prompting/README.md) · [LLM Safety](../28-llm-safety/README.md)

---

[← Previous](../02-prompting/README.md) · [Home](../README.md) · [Quick review](../Review.md) · [Next →](../04-function-calling/README.md)
