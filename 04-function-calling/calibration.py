"""Gemini tool selection on the same 50 cases. --live uses up to 100 calls."""

import argparse
import os
from collections import Counter

TOOLS = {
    "current": "Use only for a reading now or current conditions.",
    "forecast": "Use for future conditions, including tomorrow and next week.",
    "history": "Use only for observations from a past date.",
}
PERIODS = [
    ("right now", "current"),
    ("at this moment", "current"),
    ("currently", "current"),
    ("tomorrow", "forecast"),
    ("next Monday", "forecast"),
    ("in two days", "forecast"),
    ("last week", "history"),
    ("yesterday", "history"),
    ("two days ago", "history"),
    ("next weekend", "forecast"),
]
CITIES = ["Pune", "Tokyo", "London", "Cairo", "Lima"]


def declarations(tight):
    return [
        {
            "name": name,
            "description": desc if tight else "Look up weather for a place.",
            "parameters": {
                "type": "OBJECT",
                "properties": {"city": {"type": "STRING"}},
                "required": ["city"],
            },
        }
        for name, desc in TOOLS.items()
    ]


def evaluate(client, model, cases, tight):
    config = {
        "tools": [{"function_declarations": declarations(tight)}],
        "automatic_function_calling": {"disable": True},
        "temperature": 0,
    }
    confusion = Counter()
    for query, gold, city in cases:
        answer = client.models.generate_content(model=model, contents=query, config=config)
        calls = answer.function_calls or []
        label = "missing or multiple"
        if len(calls) == 1:
            label = calls[0].name if (calls[0].args or {}).get("city") == city else "bad args"
        confusion[gold, label] += 1
    correct = sum(n for (gold, label), n in confusion.items() if gold == label)
    print("Precise" if tight else "Vague", correct / len(cases), confusion)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--live", action="store_true")
    ap.add_argument("--limit", type=int, choices=range(1, 51), default=50)
    args = ap.parse_args()
    cases = [
        (f"Weather for {city} {when}?", label, city)
        for city in CITIES
        for when, label in PERIODS
    ][: args.limit]
    print("Gold labels:", Counter(label for _, label, _ in cases))
    if args.live:
        from google import genai

        with genai.Client(api_key=os.environ["GEMINI_API_KEY"]) as client:
            for tight in (False, True):
                evaluate(client, os.environ["GEMINI_MODEL"], cases, tight)
    else:
        print("Sample:", cases[0], declarations(True)[0])
