"""Fuse parallel LangChain retrievers by rank."""

from collections import Counter
from langchain_core.runnables import RunnableParallel, RunnableLambda
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "06-rag"))
sys.path.insert(0, str(ROOT / "09-lexical-search"))
from retriever_agent import index
from lexical_retriever import lexical


def fuse(channels):
    scores = Counter()
    for docs in channels.values():
        for position, doc in enumerate(docs, 1):
            scores[doc.metadata["file"]] += 1 / (60 + position)
    return scores.most_common()


dense = index().as_retriever(search_kwargs={"k": 2})
retrieve = RunnableParallel(dense=dense, exact=lexical())
chain = retrieve | RunnableLambda(fuse)
for query in ["PLAN_LIMIT", "Where can a customer get money back?", "AuditEventType"]:
    print(query, chain.invoke(query))
