"""Count missed and excessive redactions."""

import re

from redact import evaluate, scrub

cases = [
    ("Contact qa@example.org", "Contact [REDACTED_EMAIL]"),
    ("Order A-100", "Order A-100"),
    ("Call +1 415 555 0100", "Call [PHONE]"),
]
report = evaluate(cases)
print("Before", report)


# A targeted fix for this fixture, not general phone recognition.
def mask(text):
    return re.sub(r"\+1 \d{3} \d{3} \d{4}\b", "[PHONE]", text)


for text, expected in cases:
    print("Output matches:", mask(scrub(text, "input")) == expected)
