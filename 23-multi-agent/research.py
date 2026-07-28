"""Bounded research over a local brief. --live calls Gemini up to six times."""

import argparse
import json
import os
from concurrent.futures import ThreadPoolExecutor

from pydantic import BaseModel, Field

BRIEF = {
    "D1": "Checkout released at 09:12.",
    "D2": "Error rate rose at 09:10, before checkout was deployed.",
    "D3": "The database pool was exhausted from 09:09 to 09:16.",
}
TASK = "Do the observations support blaming the checkout release? Identify missing evidence."


class Plan(BaseModel):
    questions: list[str] = Field(min_length=1, max_length=3)


class Finding(BaseModel):
    claim: str
    references: list[str] = Field(min_length=1)
    gap: str


def coordinate(ask):
    plan = ask("Split this question into independent checks. " + TASK, Plan)

    def worker(question):
        report = ask(
            question + " Use only these records, citing IDs: " + json.dumps(BRIEF), Finding
        )
        if set(report.references) - BRIEF.keys():
            raise ValueError("Unknown reference")
        return report.model_dump()

    with ThreadPoolExecutor(max_workers=3) as pool:
        results = list(pool.map(worker, plan.questions))
    bundle = json.dumps(results)
    critique = ask(
        "Check temporal order, contradictions and missing evidence in "
        + bundle
        + " against "
        + json.dumps(BRIEF)
    )
    return ask(
        TASK
        + " Give a short, cited assessment. Findings: "
        + bundle
        + " Critique: "
        + critique
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--live", action="store_true")
    if parser.parse_args().live:
        from google import genai

        with genai.Client(api_key=os.environ["GEMINI_API_KEY"]) as client:

            def ask(text, schema=None):
                cfg = {"temperature": 0.1}
                if schema:
                    cfg.update(response_mime_type="application/json", response_schema=schema)
                response = client.models.generate_content(
                    model=os.environ["GEMINI_MODEL"], contents=text, config=cfg
                )
                return schema.model_validate_json(response.text) if schema else response.text

            print(coordinate(ask))
    else:
        print(TASK, BRIEF, Finding.model_json_schema()["required"])
        print("D2 precedes D1. Inspect D3 before blaming the release.")
