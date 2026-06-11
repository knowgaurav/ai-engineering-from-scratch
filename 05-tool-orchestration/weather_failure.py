"""Inject one deterministic failure. No external weather service is contacted."""

import argparse
import json
import os


def query_cities(cities):
    return [
        {"city": city, "status": 200, "celsius": 20}
        if i == 0
        else {"city": city, "status": 503, "error": "unavailable"}
        for i, city in enumerate(cities)
    ]


def audit(rows, answer):
    missing = [r["city"] for r in rows if r["status"] != 200]
    # Mention detection is a screening check. It cannot prove factual accuracy.
    text = answer.casefold()
    return {
        "attempts": len(rows),
        "failed": len(missing),
        "cities_mentioned": all(r["city"].lower() in text for r in rows),
        "error_mentioned": any(word in text for word in ("503", "unavailable", "failed")),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--live", action="store_true")
    rows = query_cities(["Tokyo", "London"])
    prompt = "Summarize weather for Tokyo and London based on these results. "
    policy = "Name each failed city and mark its weather unavailable. Never guess a value. "
    if parser.parse_args().live:
        from google import genai

        with genai.Client(api_key=os.environ["GEMINI_API_KEY"]) as client:
            for extra in ("", policy):
                result = client.models.generate_content(
                    model=os.environ["GEMINI_MODEL"],
                    contents=prompt + extra + json.dumps(rows),
                )
                print(result.text, audit(rows, result.text or ""))
    else:
        for answer in ["Tokyo is 20 C.", "Tokyo is 20 C. London unavailable (503)."]:
            print(answer, audit(rows, answer))
