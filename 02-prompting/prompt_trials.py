"""Offline: inspect the two benchmark runs. --live --runs 8 makes 120 requests."""

import argparse
import os
import re
from collections import Counter
from statistics import mean
from time import perf_counter

CASES = [
    ("grid", "Start at (1,2), east 4, north 3, west 2. Return x,y.", "3,5"),
    (
        "family",
        "Mira is Priya's mother. Raj is Mira's brother. Raj is Priya's what?",
        "uncle",
    ),
    (
        "order",
        "Order ABCD. C last, B first, D immediately before A. Return four letters.",
        "BDAC",
    ),
    (
        "box",
        "Start with red, blue, green. Swap red for gold, green for red, blue for pink. Remove gold. List colors separated by commas.",
        "pink,red",
    ),
    (
        "logic",
        "Exactly one of three boxes holds a coin. A and B are empty. Return its letter.",
        "C",
    ),
]
MODES = {
    "direct": "Return the answer only.",
    "zero": "Check the intermediate states before giving the final answer.",
    "few": "Example: start {A,B}, remove B and add C. Remaining set is {A,C}. Answer: A,C. Check the updates for the next task.",
}


def canonical(text, case):
    result = re.sub(r"\s+", "", text.lower().strip()).rstrip(".")
    return ",".join(sorted(result.split(","))) if case == "box" else result


def benchmark(client, model, n):
    for name, instruction in MODES.items():
        tokens, latencies = 0, []
        for case, question, truth in CASES:
            votes = Counter()
            for _ in range(n):
                start = perf_counter()
                result = client.models.generate_content(
                    model=model,
                    contents=f"{instruction}\n{question}\nReturn just the final value.",
                    config={"temperature": 0.7},
                )
                latencies.append(perf_counter() - start)
                tokens += result.usage_metadata.total_token_count or 0
                votes[canonical(result.text or "", case)] += 1
            winner, count = votes.most_common(1)[0]
            print(
                name,
                case,
                f"{votes[canonical(truth, case)]}/{n}",
                "majority",
                winner if count > n / 2 else "undecided",
            )
        print(name, tokens, "tokens", round(mean(latencies), 2), "seconds per call")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--live", action="store_true")
    parser.add_argument("--runs", type=int, default=1, choices=range(1, 9))
    args = parser.parse_args()
    if args.live:
        from google import genai

        with genai.Client(api_key=os.environ["GEMINI_API_KEY"]) as client:
            benchmark(client, os.environ["GEMINI_MODEL"], args.runs)
    else:
        for source, scores, totals in [
            ("Sample A", [5, 5, 5], [213, 1242, 2010]),
            ("Sample B", [4, 5, 5], [213, 1089, 2024]),
        ]:
            for mode, correct, tokens in zip(MODES, scores, totals):
                print(
                    source,
                    mode,
                    f"{correct}/5",
                    tokens,
                    "tokens",
                    round(tokens / correct, 1),
                    "per correct answer",
                )
        print("Inventory lift:", 8 / 40, "overall. Lift on other cases:", 0 / 32)
