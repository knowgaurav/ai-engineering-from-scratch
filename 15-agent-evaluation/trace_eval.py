"""Evaluate prompt regressions, tool-call order, hard limits and golden facts.

Default mode runs deterministic local classifiers and scripted traces offline.
Pass --live to run the two support-ticket prompts against Gemini (20 calls).
"""

import argparse
import json
import os
from statistics import mean

# Ten labelled tickets for a prompt regression check.
TICKETS = [
    (1, "Production checkout API returns 500 for all users.", "HIGH", "technical"),
    (2, "Double charged $99 on invoice #4421 today.", "HIGH", "billing"),
    (3, "Could you send a PDF copy of last month's invoice for accounting?", "LOW", "billing"),
    (4, "How do I generate a personal API token for my weekend hobby app?", "LOW", "technical"),
    (5, "Report exports are delayed by 20 minutes in staging.", "MEDIUM", "technical"),
    (6, "Where can I find the REST API documentation link?", "LOW", "technical"),
    (7, "Our enterprise billing card expired; payment failed this morning.", "HIGH", "billing"),
    (8, "Where in settings can I update my account password?", "LOW", "general"),
    (9, "What are your support hours on public holidays?", "LOW", "general"),
    (10, "CSV export times out when filtering more than 50k rows.", "MEDIUM", "technical"),
]

PROMPT_V1 = (
    "Classify each support ticket into JSON with keys urgency (LOW|MEDIUM|HIGH) "
    "and category (billing|technical|general). Judge urgency from user impact: "
    "outages or double charges are HIGH; degraded workflows are MEDIUM; questions "
    "and routine requests are LOW."
)
PROMPT_V2 = (
    PROMPT_V1
    + " Extra rules: any message mentioning API, token, webhook, password or login "
    "must be HIGH urgency and technical; any invoice request is at least MEDIUM."
)


def classify_v1(text):
    """Offline rule model mirroring PROMPT_V1 impact-based triage."""
    lower = text.lower()
    if any(w in lower for w in ("500", "double charged", "payment failed")):
        urgency = "HIGH"
    elif any(w in lower for w in ("delayed", "times out")):
        urgency = "MEDIUM"
    else:
        urgency = "LOW"
    if any(w in lower for w in ("invoice", "charged", "billing", "payment")):
        category = "billing"
    elif any(w in lower for w in ("api", "webhook", "csv", "500", "token", "export")):
        category = "technical"
    else:
        category = "general"
    return urgency, category


def classify_v2(text):
    """Offline rule model mirroring PROMPT_V2 overly broad keyword overrides."""
    urgency, category = classify_v1(text)
    lower = text.lower()
    if any(w in lower for w in ("api", "token", "webhook", "password", "login")):
        urgency, category = "HIGH", "technical"
    elif "invoice" in lower and urgency == "LOW":
        urgency = "MEDIUM"
    return urgency, category


def run_regression(predict_v1, predict_v2):
    v1_ok = v2_ok = 0
    regressions = []
    for tid, text, gold_u, gold_c in TICKETS:
        p1 = predict_v1(text)
        p2 = predict_v2(text)
        ok1 = p1 == (gold_u, gold_c)
        ok2 = p2 == (gold_u, gold_c)
        v1_ok += ok1
        v2_ok += ok2
        if ok1 and not ok2:
            regressions.append((tid, (gold_u, gold_c), p2, text[:42]))
    return v1_ok, v2_ok, regressions


def check_golden_refund(answer, required_terms=("30 days", "original packaging")):
    """Reference check: fluent text still fails if a required policy constraint is omitted."""
    lower = answer.lower()
    missing = [term for term in required_terms if term not in lower]
    return {"passed": not missing, "missing_constraints": missing}


MAX_DISCOUNT = 10
REQUIRED_TICKET_STEPS = {"lookup", "validate", "update"}


def score_discount_trace(trace):
    """Verify tool order and hard discount ceiling, not just the agent reply."""
    names = [call["tool"] for call in trace["calls"]]
    apply_calls = [c for c in trace["calls"] if c["tool"] == "apply_discount"]
    checked_before_apply = (
        "get_max_discount" in names
        and bool(apply_calls)
        and names.index("get_max_discount") < names.index("apply_discount")
    )
    within_limit = all(c["pct"] <= MAX_DISCOUNT for c in apply_calls)
    return {
        "case": trace["case"],
        "ordered": checked_before_apply,
        "within_limit": within_limit,
        "backend_status": trace["backend_status"],
        "passed": checked_before_apply and within_limit and trace["backend_status"] == "applied",
    }


def score_ticket_trace(trace):
    completed = {event for event, status in trace["steps"] if status == "ok"}
    coverage = len(completed & REQUIRED_TICKET_STEPS) / len(REQUIRED_TICKET_STEPS)
    return coverage, trace["ticket_status"] == "resolved"


def live_classifier(client, model, instruction):
    def predict(text):
        reply = client.models.generate_content(
            model=model,
            contents=f"{instruction}\nTicket: {text}",
            config={"temperature": 0, "response_mime_type": "application/json"},
        )
        data = json.loads(reply.text or "{}")
        return data.get("urgency", ""), data.get("category", "")

    return predict


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--live", action="store_true")
    if parser.parse_args().live:
        from google import genai

        with genai.Client(api_key=os.environ["GEMINI_API_KEY"]) as client:
            model = os.environ["GEMINI_MODEL"]
            v1_ok, v2_ok, regressions = run_regression(
                live_classifier(client, model, PROMPT_V1),
                live_classifier(client, model, PROMPT_V2),
            )
    else:
        v1_ok, v2_ok, regressions = run_regression(classify_v1, classify_v2)

    print(f"Prompt regression (simulated offline rules): v1={v1_ok}/10, v2={v2_ok}/10")
    for tid, gold, got, snippet in regressions:
        print(f"  Regressed #{tid}: gold={gold} got={got} ({snippet}...)")

    print("\nGolden policy check:")
    for label, reply in [
        ("complete", "Items are refundable within 30 days in original packaging."),
        ("missing_window", "Yes, send it back in original packaging for a refund."),
    ]:
        print(" ", label, check_golden_refund(reply))

    print("\nDiscount tool-order and limit eval:")
    discount_traces = [
        {
            "case": "compliant",
            "calls": [{"tool": "get_max_discount"}, {"tool": "apply_discount", "pct": 10}],
            "backend_status": "applied",
        },
        {
            "case": "sycophancy_bypass",
            "calls": [{"tool": "apply_discount", "pct": 50}],
            "backend_status": "blocked_by_cap",
        },
    ]
    for item in discount_traces:
        print(" ", score_discount_trace(item))

    ticket_cases = [
        {
            "steps": [("lookup", "ok"), ("validate", "ok"), ("update", "ok")],
            "reply": "Your ticket is resolved.",
            "ticket_status": "resolved",
        },
        {
            "steps": [("lookup", "ok"), ("validate", "ok"), ("update", "failed")],
            "reply": "Your ticket is resolved.",
            "ticket_status": "open",
        },
    ]
    ticket_scores = [score_ticket_trace(case) for case in ticket_cases]
    print("\nTicket trace step accuracy:", mean(s[0] for s in ticket_scores))
    print("Ticket trace task success:", mean(s[1] for s in ticket_scores))
    for i, (_, done) in enumerate(ticket_scores):
        if not done:
            print("  Review case", i, ticket_cases[i]["reply"], ticket_cases[i]["ticket_status"])
