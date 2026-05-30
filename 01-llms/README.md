---
aliases: ["01 · Understanding LLMs", "Temperature"]
tags: [ai/llms]
---

# 01 · Understanding LLMs

**The same phone review produced 20 different free-text replies in 20 calls.** The camera and design were praised, battery life was criticized. Should a sentiment pipeline treat differences in wording as different predictions?

![How often did the reply repeat?](diagrams/01-llms-concept.png)

> [!question]- Does 85% agreement mean 85% accuracy?
> No. Seventeen replies matched each other. You still need a labelled review to check whether they were right.

[Visual review](../Visual-Review.md#Chapter%2001%20%C2%B7%20Understanding%20LLMs) · [Worked example](../Python.md#01-04)

## Topics and examples

> [!example]- Six examples at a glance
> ![LLMs · six experiments](diagrams/01-llms-examples.png)
>
> **Open code** · [01](../Python.md#01-01) · [02](../Python.md#01-02) · [03](../Python.md#01-03) · [04](../Python.md#01-04) · [05](../Python.md#01-05) · [06](../Python.md#01-06)

1. [Estimate next-token probabilities from counts](../Python.md#01-01) · [next_token.py](next_token.py)
2. [Sample tokens at different temperatures](../Python.md#01-02) · [sampling.py](sampling.py)
3. [Observe how rounding changes a near tie](../Python.md#01-03) · [quantization.py](quantization.py)
4. [Compare exact and normalized response agreement](../Python.md#01-04) · [variance.py](variance.py)
5. [Select a model under accuracy and context limits](../Python.md#01-05) · [model_choice.py](model_choice.py)
6. **[Choose a LangChain chat model and inspect messages](../Python.md#01-06)** · [chat_model.py](chat_model.py)

`invoke` returns an `AIMessage`. Compare the text and optional usage metadata. [All examples](../Python.md#ch01)

## Revision notes

### Read the experiment

Compare two prompts on the same model and review. The second asks for a sentiment label and an entity list in JSON. Each prompt runs 20 times.

| Prompt | Distinct replies | Most common reply |
|---|---:|---:|
| Open response | 20 | 1/20 = 5% |
| Constrained fields | 2 | 17/20 = 85% |

**Consistency = frequency of the most common response / total responses.** This is exact-text agreement. A different entity order changes the score even if the result means the same thing. Even 100% agreement would leave correctness unmeasured.

### Why variation happens

An LLM predicts a distribution for the next token, which may be part of a word. Every chosen token changes the context for the following prediction. For T > 0, the probability of a token is proportional to `exp(logit / T)`. Sampling is stochastic. Lower temperature sharpens that distribution. A deterministic selection rule always picks the same token for identical scores and tie-breaking. Greedy decoding selects a maximum, but near ties can flip with batching, rounding, hardware or quantization.

A constrained prompt narrows plausible answers. A schema can additionally restrict which structures are valid. Reserve response space in the context window for the extra fields.

### Interview decision

For model selection, measure raw agreement, normalized agreement, label accuracy, parsing failures, latency and tokens on the same reviews. A model that always answers “positive” can score 100% consistency and fail every mixed review.

## Interview questions

**Does a lower temperature make an answer correct?**  
It concentrates the distribution. A consistently wrong answer is still possible.

**Why reserve output space?**  
A long prompt can leave too little room for a complete response.

**When is a smaller model enough?**  
When it meets the quality target on representative examples within the latency budget.

## Quick revision

- Tokens consume context.
- Temperature changes sampling.
- Measure repeatability separately from accuracy.

**Related** · [Structured Outputs and Reliability](../03-structured-output/README.md) · [Performance and Cost Optimization](../31-cost-and-latency/README.md)

---

[Home](../README.md) · [Quick review](../Review.md) · [Next →](../02-prompting/README.md)
