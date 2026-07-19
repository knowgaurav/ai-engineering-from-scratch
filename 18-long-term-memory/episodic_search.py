"""Retrieve prior incidents inside an owner scope."""

from fastembed import TextEmbedding

events = [
    ("team-a", "SQLite pool exhaustion fixed by a connection cap"),
    ("team-b", "Database connections exhausted after deployment"),
    ("team-a", "Corrected currency display"),
]
model = TextEmbedding("sentence-transformers/all-MiniLM-L6-v2", threads=2)
query = next(model.embed(["How did we resolve the database connection issue?"]))
for owner in ("team-a", "team-b", "team-c"):
    docs = [t for team, t in events if team == owner]
    if not docs:
        print(owner, "No accessible incidents")
        continue
    print(owner, max(zip([float(query @ v) for v in model.embed(docs)], docs)))
