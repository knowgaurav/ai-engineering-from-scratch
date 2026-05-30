"""Use --live for 40 paid requests by default. Otherwise analyze the sample counts."""

import argparse
import json
import os
from collections import Counter
from statistics import mean
from time import perf_counter

REVIEW = "Fantastic camera and sleek case. The battery barely lasts half a day."
TASK = f"Identify the sentiment and the product features in this review: {REVIEW}"
FORMAT = " Return only JSON with sentiment (Positive/Negative/Mixed) and entities (list of strings)."


def agreement(counts):
    return max(counts) / sum(counts)


def normalize(raw):
    obj = json.loads(raw.strip().removeprefix("```json").removesuffix("```"))
    if obj["sentiment"] not in ("Positive", "Negative", "Mixed"):
        raise ValueError("Unexpected sentiment")
    if not isinstance(obj["entities"], list) or not all(
        isinstance(x, str) for x in obj["entities"]
    ):
        raise ValueError("Expected entity names")
    return obj["sentiment"], tuple(sorted(x.casefold().strip() for x in obj["entities"]))


def trial(client, model, prompt, repeats):
    raw, parsed, seconds = Counter(), Counter(), []
    for _ in range(repeats):
        start = perf_counter()
        response = client.models.generate_content(
            model=model, contents=prompt, config={"temperature": 0.7}
        )
        seconds.append(perf_counter() - start)
        answer = response.text or ""
        raw[answer] += 1
        try:
            parsed[normalize(answer)] += 1
        except (ValueError, KeyError, TypeError):
            continue
    print(
        len(raw),
        "distinct",
        f"exact={agreement(raw.values()):.1%}",
        f"mean={mean(seconds):.2f}s",
    )
    if prompt.endswith(FORMAT):
        print("Schema failures:", repeats - sum(parsed.values()))
        if parsed:
            print("Normalized agreement among valid replies:", agreement(parsed.values()))
            print(
                "Correct labels / attempts:",
                sum(n for (label, _), n in parsed.items() if label == "Mixed") / repeats,
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--live", action="store_true")
    parser.add_argument("--runs", type=int, default=20, choices=range(1, 21))
    args = parser.parse_args()
    if args.live:
        from google import genai

        with genai.Client(api_key=os.environ["GEMINI_API_KEY"]) as client:
            for prompt in (TASK, TASK + FORMAT):
                print(prompt)
                trial(client, os.environ["GEMINI_MODEL"], prompt, args.runs)
    else:
        for name, counts in [("free", [1] * 20), ("constrained", [17, 3])]:
            print(name, len(counts), "distinct", f"agreement={agreement(counts):.1%}")
        print("Run with --live --runs 2 for four fresh calls.")
