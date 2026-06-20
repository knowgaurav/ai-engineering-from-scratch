"""Filter Qdrant points before ranking."""

from qdrant_client import QdrantClient, models as m

db = QdrantClient(":memory:")
db.create_collection(
    "periods", vectors_config=m.VectorParams(size=2, distance=m.Distance.COSINE)
)
rows = [
    ("2025Q1", 10, [1.0, 0.0]),
    ("2026Q1", 15, [0.9, 0.1]),
    ("2026Q2", 20, [0.8, 0.2]),
]
db.upsert(
    "periods",
    points=[
        m.PointStruct(id=i, vector=v, payload={"period": p, "revenue": n})
        for i, (p, n, v) in enumerate(rows)
    ],
)
for period in [None, "2026Q1", "2027Q1"]:
    scope = (
        m.Filter(
            must=[m.FieldCondition(key="period", match=m.MatchValue(value=period))]
        )
        if period
        else None
    )
    hits = db.query_points(
        "periods", query=[1.0, 0.0], query_filter=scope, limit=1
    ).points
    print(period, hits[0].payload if hits else "No evidence")
db.close()
