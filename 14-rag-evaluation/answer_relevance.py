"""Compare question fit with factual support."""

from fastembed import TextEmbedding

# A local similarity proxy. Check factual claims separately.
texts = [
    "What is the enterprise refund period?",
    "The enterprise refund period is 30 days.",
    "The enterprise refund period is 365 days.",
    "Login creates a session.",
]
q, *answers = TextEmbedding("sentence-transformers/all-MiniLM-L6-v2", threads=2).embed(
    texts
)
for text, v in zip(texts[1:], answers):
    print(round(float(q @ v), 3), text, "matches reference:", text == texts[1])
