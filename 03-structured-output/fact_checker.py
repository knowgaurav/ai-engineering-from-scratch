"""Offline fixture or --live for extraction, three votes per claim and synthesis."""

import argparse
import json
import os
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from typing import Literal

from pydantic import BaseModel, Field

ARTICLE = "Tokyo is in Japan. A week has eight days. This place is beautiful."
KNOWN = {
    "Tokyo is in Japan.": ("SUPPORTED", "Tokyo is Japan's capital."),
    "A week has eight days.": ("REFUTED", "One week has seven days."),
}


class Claims(BaseModel):
    quotes: list[str] = Field(max_length=30)


class Vote(BaseModel):
    verdict: Literal["SUPPORTED", "REFUTED", "UNVERIFIABLE"]
    confidence: float = Field(ge=0, le=1)
    reason: str


def decide(ballots, expected=3):
    counts = Counter(v.verdict for v in ballots if v and v.confidence >= 0.7)
    if counts and max(counts.values()) > expected / 2:
        return counts.most_common(1)[0][0]
    return "UNVERIFIABLE"


def run(generate=None):
    claims = (
        generate(
            "Extract exact standalone factual quotes only. Omit opinions. Article: "
            + ARTICLE,
            Claims,
            0.2,
        ).quotes
        if generate
        else list(KNOWN)
    )
    rows = []
    for quote in dict.fromkeys(claims):
        if not quote or ARTICLE.count(quote) != 1:
            raise ValueError("Ambiguous source span")
        start = ARTICLE.index(quote)

        def verify(index):
            if not generate:
                if index == 2:
                    return None  # one missing response
                label, reason = KNOWN[quote]
                return Vote(verdict=label, confidence=0.95, reason=reason)
            try:
                return generate(
                    "Rate this claim. Abstain when uncertain. Claim: " + quote, Vote, 0.7
                )
            except (ValueError, TimeoutError):
                return None

        with ThreadPoolExecutor(max_workers=3) as pool:
            votes = list(pool.map(verify, range(3)))
        rows.append(
            {
                "id": f"c{start}",
                "span": [start, start + len(quote)],
                "text": quote,
                "result": decide(votes),
                "votes": [v.model_dump() if v else None for v in votes],
            }
        )
    print(json.dumps(rows, indent=2))
    totals = Counter(r["result"] for r in rows)
    print("Fixed totals:", dict(totals))
    if generate and rows:
        print(
            generate(
                "Summarize the fixed counts in a sentence. " + json.dumps(totals), None, 0
            )
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--live", action="store_true")
    if parser.parse_args().live:
        from google import genai

        with genai.Client(api_key=os.environ["GEMINI_API_KEY"]) as client:

            def generate(prompt, schema, temp):
                config = {"temperature": temp}
                if schema:
                    config.update(
                        response_mime_type="application/json", response_schema=schema
                    )
                reply = client.models.generate_content(
                    model=os.environ["GEMINI_MODEL"], contents=prompt, config=config
                )
                return schema.model_validate_json(reply.text or "") if schema else reply.text

            run(generate)
    else:
        run()
