---
aliases: ["15 · LLM and Agent Evaluation", "LLM judge"]
tags: [ai/evaluation]
---

# 15 · LLM and Agent Evaluation

A support agent can write a convincing confirmation without updating the ticket, or skip a policy check when a user pleads for a discount. Score persisted state, tool order and text together.

![Did the ticket really close?](diagrams/15-agent-evaluation-concept.png)

> [!question]- Why does a trace with five successful steps out of six resolve only half the tickets?
> One failed update leaves its ticket open. Score the saved status separately from step coverage and the wording of the reply.

[Visual review](../Visual-Review.md#Chapter%2015%20%C2%B7%20LLM%20and%20Agent%20Evaluation) · [Worked example](../Python.md#15-04)

## Topics and examples

> [!example]- Six examples at a glance
> ![Agent grading · six checks](diagrams/15-agent-evaluation-examples.png)
>
> **Open code** · [01](../Python.md#15-01) · [02](../Python.md#15-02) · [03](../Python.md#15-03) · [04](../Python.md#15-04) · [05](../Python.md#15-05) · [06](../Python.md#15-06)

1. [Locate prompt regressions by ticket category](../Python.md#15-01) · [regression_slices.py](regression_slices.py)
2. [Compare rubric scores with human labels](../Python.md#15-02) · [rubric.py](rubric.py)
3. [Detect order bias with swapped answer pairs](../Python.md#15-03) · [judge_bias.py](judge_bias.py)
4. [Score task outcomes, required actions and policy](../Python.md#15-04) · [trace_eval.py](trace_eval.py)
5. [Block a release on critical failures](../Python.md#15-05) · [release_gate.py](release_gate.py)
6. **[Grade LangChain tool traces and resulting state](../Python.md#15-06)** · [agent_grader.py](agent_grader.py)

Compare tool messages with the actual ticket ID updated by the agent. [All examples](../Python.md#ch15)

## Revision notes

### Design T-shaped evaluations

Use broad checks for format and tone, then deeper checks for costly failures such as unauthorized discounts.

- **Deterministic assertions** validate schemas, tool order, persisted state and task outputs (such as valid SQL or existing citations). ROUGE misses valid paraphrases; BERTScore handles paraphrases but makes thresholding fuzzy.
- **LLM-as-a-judge** scores open text with an anchored pointwise rubric and justification, or compares against a golden reference to catch omitted constraints (such as a 30-day return window). Watch for position, length, egocentric and sycophancy bias, plus run-to-run variance.
- **Human evaluation** calibrates judges and checks high-impact decisions. Review disagreements and a sample of ordinary cases to avoid selection bias.

### Placement and regression testing

Run deterministic checks synchronously around execution, and LLM judges asynchronously post-workflow, in canary, in shadow traffic or in adversarial simulation. **Evals** measure violations; **guardrails** block execution at runtime.

Compare prompt versions on identical inputs. Keyword overrides for `API`, `token`, `password` and `invoice` dropped ticket accuracy from **10/10** to **6/10** by escalating routine requests. Separately, a discount agent might skip `get_max_discount` and offer 50%. Enforce the ceiling in the backend.

The ticket demo completes five of six required steps (83.3% step accuracy), yet resolves only one of two tickets (50% task success). In LangSmith, compare both versions on the same dataset and open the failed update span.

## Interview questions

**Why combine deterministic checks and LLM judges?**  
Rules enforce objective constraints cheaply; calibrated judges score open-ended qualities like empathy and actionability.

**How does an eval differ from a guardrail?**  
An eval detects or measures failures offline or asynchronously; a guardrail blocks an unsafe action before it executes.

**When must humans review outputs?**  
For new models, safety-critical changes, judge calibration or when offline scores diverge from user outcomes.

## Quick revision

- Build T-shaped suites: broad coverage, deep critical checks.
- Verify persisted state and tool order, not just replies.
- Gate prompt changes on a fixed regression set.
- Calibrate judges and sample production traces with humans.

**Related** · [Structured Outputs and Reliability](../03-structured-output/README.md) · [Observability and Monitoring](../32-observability/README.md)

---

[← Previous](../14-rag-evaluation/README.md) · [Home](../README.md) · [Quick review](../Review.md) · [Next →](../16-context/README.md)
