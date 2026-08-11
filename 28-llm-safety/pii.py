"""Compare field masking and redaction by channel."""

from redact import scrub, before_model_audit

sample = "Contact help@example.org, reference CUST-123456, card 4111 1111 1111 1111"
for source in ("input", "tool", "output"):
    cleaned = scrub(sample, source)
    print(source, cleaned, before_model_audit(cleaned))
    print("Customer ID still visible:", "CUST-" in cleaned)
