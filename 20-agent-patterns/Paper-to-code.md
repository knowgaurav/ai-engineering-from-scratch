# From a research paper to a verifiable implementation

[Agent patterns](README.md) · [Repair loop](../19-agents/README.md) · [Step scoring](../15-agent-evaluation/README.md)

Build a command-line paper reader. The design constraint is correctness within a fixed number of steps. Use Isolation Forest as the target algorithm. The generated implementation is evaluated on synthetic data.

![Why outliers split off early](diagrams/20-agent-patterns-project.png)

> [!question]- Why can a program exit successfully and still fail this check?
> A working implementation should give isolated points shorter average paths. Check that behavior over many random trees, even when the program prints a result.

[Visual review](../Visual-Review.md#Project%2020%20%C2%B7%20From%20a%20research%20paper%20to%20a%20verifiable%20implementation) · [Worked example](../Python.md#20-05)

## What belongs in the loop?

| Tool | Observation that determines the next action |
|---|---|
| Extract section | Method text, equations and assumptions, or a missing-section error |
| Write candidate | A revision ID and changed lines in a scratch buffer |
| Run candidate | Exit status, bounded output and failed checks from an isolated executor |
| Finish | Only accept the current revision after its checks pass |

A failed run should supply the smallest useful error to the next attempt. Keep the paper and current revision available by reference. Repeatedly attaching every previous source listing and full process output inflates the prompt.

**Stopping rule.** The design limits the loop to 20 steps. Stop earlier on a verified result. If time runs out, return the last attempted revision with the unresolved failure. A subprocess alone does not isolate arbitrary generated code.

![Paper implementation loop](diagrams/case.svg)

## Reconstruct the algorithm

Choose a random feature and a split between its minimum and maximum. Repeat recursively until the points stop separating or the depth limit is reached. An isolated outlier should need fewer splits than a typical point.

The [one-dimensional implementation](isolation_forest.py) scores each point as `2^(−mean_path / c(sample_size))`. It corrects the path length for leaves with multiple observations. Unlike the full paper, this focused version has one feature and needs no feature-selection step.

## Read the evidence

Suppose a classifier produces 78 true positives, 17 false positives and 26 false negatives. Precision is 78/95 ≈ 82.1% and recall is 78/104 = 75%. The Python example uses a separate, smaller dataset. Change the random seed and inspect whether the outliers still outrank ordinary values.
