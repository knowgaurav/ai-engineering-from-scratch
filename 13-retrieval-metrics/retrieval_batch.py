"""Evaluate a LangChain retriever in batches."""

from pathlib import Path
from langchain_core.runnables import RunnableConfig
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "06-rag"))
from retriever_agent import index

queries = {
    "What is the enterprise refund window?": {"billing.py"},
    "Who verifies login sessions?": {"auth.py"},
    "How does task creation check a user's quota and log a failure?": {
        "tasks.py",
        "auth.py",
        "billing.py",
        "audit.py",
    },
}
db = index()
for k in [1, 2, 4]:
    retriever = db.as_retriever(search_kwargs={"k": k})
    # Keep each cutoff identifiable in a trace without logging the query text.
    settings = RunnableConfig(
        run_name=f"retrieval-k{k}", max_concurrency=2, metadata={"k": k}
    )
    results = retriever.batch(list(queries), config=settings)
    for (question, gold), hits in zip(queries.items(), results, strict=True):
        found = {doc.metadata["file"] for doc in hits}
        correct = len(found & gold)
        print(
            question,
            "k",
            k,
            "precision",
            correct / k,
            "recall",
            correct / len(gold),
            "missing",
            sorted(gold - found),
        )
