"""Expose BM25 as a LangChain BaseRetriever."""

from langchain_core.retrievers import BaseRetriever
from langchain_core.documents import Document
from bm25 import rank
from pathlib import Path


class CodeBM25(BaseRetriever):
    files: dict[str, str]
    k: int = 2

    def _get_relevant_documents(self, query, *, run_manager):
        hits = rank(query, self.files)
        return [
            Document(
                page_content=self.files[name], metadata={"file": name, "bm25": score}
            )
            for name, score in hits[: self.k]
        ]


def lexical():
    repo = Path(__file__).resolve().parents[1] / "sample_repo"
    return CodeBM25(files={p.name: p.read_text() for p in sorted(repo.glob("*.py"))})


if __name__ == "__main__":
    retriever = lexical()
    for query in (
        "PLAN_LIMIT",
        "refund_window_days",
        "money back",
        "NONEXISTENT_SYMBOL",
    ):
        print(query, [d.metadata for d in retriever.invoke(query)])
