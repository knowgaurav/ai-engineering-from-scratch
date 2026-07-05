"""Route queries with LangChain RunnableBranch."""

import re
from langchain_core.runnables import RunnableBranch, RunnableLambda
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "06-rag"))
sys.path.insert(0, str(ROOT / "09-lexical-search"))
from retriever_agent import index
from lexical_retriever import lexical


def symbol(query):
    return bool(re.fullmatch(r"[A-Za-z]+(?:_[A-Za-z]+)+", query))


dense = index().as_retriever(search_kwargs={"k": 2})


def describe(channel):
    return RunnableLambda(lambda hits: (channel, [d.metadata["file"] for d in hits]))


router = RunnableBranch(
    (symbol, lexical() | describe("lexical")), dense | describe("dense")
)
# Split a mixed question before routing. Preserve the results of each branch.
parts = ["PLAN_LIMIT", "how long before I lose refund eligibility?", "UNKNOWN_CONSTANT"]
for question, result in zip(parts, router.batch(parts)):
    print(question, result)
