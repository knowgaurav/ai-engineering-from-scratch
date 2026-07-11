"""Separate faithfulness from answer correctness."""

# Deterministic structured claims let us check support without an LLM judge.
truth = {"starter": 14, "enterprise": 30}
context = {"starter": 14}


def grade(answer):
    supported = {k for k, v in answer.items() if context.get(k) == v}
    correct = {k for k, v in answer.items() if truth.get(k) == v}
    return {
        "supported": supported,
        "correct": correct,
        "missing": truth.keys() - answer.keys(),
    }


for response in [{"starter": 14}, {"enterprise": 30}, {"enterprise": 14}, truth]:
    print(response, grade(response))
