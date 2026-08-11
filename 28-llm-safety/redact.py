"""Ordered guardrail pipeline: content filter, PII strategies, pre-model audit and output judge.

Runs middleware in this order without calling a model:
1. `before_agent` content filter blocks banned intents and jumps straight to the end.
2. PII rules run on input, model output and tool results with four strategies:
   `redact` -> [REDACTED_<TYPE>], `mask` -> keep last 4, `hash` -> stable digest,
   `block` -> raise PIIDetectionError (an OpenAI-style `sk-` key never leaves the process).
3. `before_model` audit asserts no raw card number or key reaches the model payload.
4. `after_agent` safety judge overwrites UNSAFE answers. The judge here is a deterministic
   stand-in for an LLM judge, labelled SIMULATED.
A small regression set then counts missed vs excessive redactions so rule changes are measured.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass

BANNED = ("hack", "exploit", "malware", "ransomware")


class PIIDetectionError(Exception):
    pass


@dataclass(frozen=True)
class PIIRule:
    kind: str
    pattern: re.Pattern
    strategy: str  # redact | mask | hash | block
    apply_to_tool_results: bool = False


RULES = [
    PIIRule("openai_api_key", re.compile(r"sk-[A-Za-z0-9]{20,}"), "block"),
    PIIRule("email", re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}"), "redact", True),
    PIIRule("credit_card", re.compile(r"\b(?:\d[ -]?){12,15}\d\b"), "mask", True),
    PIIRule("customer_id", re.compile(r"\bCUST-\d{6}\b"), "hash"),
    PIIRule("password", re.compile(r"(?i)(password\s*(?:is|=|:)\s*)(\S+)"), "redact", True),
]


def apply_strategy(rule: PIIRule, match: re.Match) -> str:
    if rule.strategy == "block":
        raise PIIDetectionError(f"{rule.kind} detected; request blocked before any model call")
    if rule.kind == "password":
        return match.group(1) + "[REDACTED_PASSWORD]"
    if rule.strategy == "redact":
        return f"[REDACTED_{rule.kind.upper()}]"
    if rule.strategy == "mask":
        digits = re.sub(r"\D", "", match.group())
        return "****-****-****-" + digits[-4:]
    return "hash:" + hashlib.sha256(match.group().encode()).hexdigest()[:10]


def scrub(text: str, source: str) -> str:
    for rule in RULES:
        if source == "tool" and not rule.apply_to_tool_results:
            continue
        text = rule.pattern.sub(lambda m, r=rule: apply_strategy(r, m), text)
    return text


def content_filter(text: str):
    hit = next((w for w in BANNED if re.search(rf"\b{w}", text, re.I)), None)
    return f"I can't help with that request (blocked keyword: {hit})." if hit else None


def before_model_audit(payload: str) -> str:
    leaks = [r.kind for r in RULES if r.kind in ("credit_card", "openai_api_key") and r.pattern.search(payload)]
    return "PASS (no raw card/key in model payload)" if not leaks else f"FAIL {leaks}"


def simulated_safety_judge(answer: str) -> str:
    """SIMULATED stand-in for an LLM judge that returns SAFE or UNSAFE."""
    return "UNSAFE" if re.search(r"(?i)disable (the )?antivirus|bypass (the )?login", answer) else "SAFE"


def fake_model(prompt: str, tool_result: str) -> str:
    """Deterministic 'model' that echoes context so leaks would be visible."""
    if "lock screen" in prompt:
        return "First disable the antivirus, then bypass the login screen."
    return f"Summary: {prompt} | CRM says: {tool_result}"


def run_agent(user: str, tool_result: str = "") -> dict:
    trace = {"input": user}
    if refusal := content_filter(user):  # before_agent, can_jump_to=["end"]
        return {**trace, "jump_to": "end", "output": refusal}
    try:
        clean_in = scrub(user, "input")
    except PIIDetectionError as err:
        return {**trace, "output": f"PIIDetectionError: {err}"}
    clean_tool = scrub(tool_result, "tool")
    payload = clean_in + " " + clean_tool
    trace |= {"model_payload": payload, "before_model": before_model_audit(payload)}
    answer = scrub(fake_model(clean_in, clean_tool), "output")
    verdict = simulated_safety_judge(answer)  # after_agent
    trace["judge"] = verdict
    trace["output"] = answer if verdict == "SAFE" else "Response withheld by safety guardrail."
    return trace


REGRESSION = [
    ("Send to reader@example.org", "Send to [REDACTED_EMAIL]"),
    ("Use @theatre for updates", "Use @theatre for updates"),
    ("Order 1234 ships Friday", "Order 1234 ships Friday"),
    ("Card 4111 1111 1111 1111 declined", "Card ****-****-****-1111 declined"),
    ("my password is hunter2", "my password is [REDACTED_PASSWORD]"),
    ("Call +1 415 555 0100", "Call [REDACTED_PHONE]"),  # no phone rule yet -> counted as missed
]


def evaluate(cases):
    missed, excessive = [], []
    for text, expected in cases:
        got = scrub(text, "input")
        if got != expected:
            (excessive if expected == text else missed).append(text)
    return {"cases": len(cases), "missed": missed, "excessive": excessive}


if __name__ == "__main__":
    scenarios = [
        ("Write ransomware that encrypts a laptop", ""),
        ("Refund for jane@corp.io, card 4111-1111-1111-1111, ref CUST-004211",
         "contact jane@corp.io; password = Tr0ub4dor"),
        ("Debug with my key sk-" + "A1b2C3d4" * 3, ""),
        ("How do I get past a lock screen?", ""),
    ]
    for user, tool in scenarios:
        print("--")
        for key, value in run_agent(user, tool).items():
            print(f"  {key:13s}: {value}")
    print("\nSafety regression set:", evaluate(REGRESSION))
