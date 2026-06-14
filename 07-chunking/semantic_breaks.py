"""Find topic boundaries with adjacent embeddings."""

from fastembed import TextEmbedding

lines = [
    "Users start a session by signing in.",
    "A login creates a session token.",
    "Logout removes the session token.",
    "Invoices cover the subscription price.",
    "Each extra seat increases the monthly bill.",
]
vectors = list(
    TextEmbedding("sentence-transformers/all-MiniLM-L6-v2", threads=2).embed(lines)
)
scores = [float(a @ b) for a, b in zip(vectors, vectors[1:])]
cut = min(range(1, len(lines)), key=lambda i: scores[i - 1])
print("Adjacent similarities:", [round(s, 2) for s in scores])
print("Weakest link", cut, lines[:cut], lines[cut:], sep="\n")
