"""Give a LangChain agent a code retriever."""

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_core.tools.retriever import create_retriever_tool
from langchain_core.prompts import PromptTemplate
from langchain.agents import create_agent
from langchain.agents.middleware import ToolCallLimitMiddleware
from fastembed import TextEmbedding
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "01-llms"))
from chat_model import chat, request


class MiniLM(Embeddings):
    """Use the same local encoder for indexing and querying."""

    def __init__(self):
        self.encoder = TextEmbedding(
            "sentence-transformers/all-MiniLM-L6-v2", threads=2
        )

    def embed_documents(self, texts):
        return [v.tolist() for v in self.encoder.embed(texts)]

    def embed_query(self, text):
        return self.embed_documents([text])[0]


def documents():
    return [
        Document(page_content=p.read_text(), metadata={"file": p.name})
        for p in sorted((ROOT / "sample_repo").glob("*.py"))
    ]


def index():
    return InMemoryVectorStore.from_documents(documents(), embedding=MiniLM())


def search_tool():
    return create_retriever_tool(
        index().as_retriever(search_kwargs={"k": 2}),
        "search_code",
        "Find source files for a billing or account question.",
        document_prompt=PromptTemplate.from_template("{file}\n{page_content}"),
        response_format="content_and_artifact",
    )


if __name__ == "__main__":
    question = "How long is the refund window for an enterprise plan?"
    model = chat(
        request("search_code", "search-1", query=question),
        "30 days (billing.py).",
        live="--live" in sys.argv,
    )
    agent = create_agent(
        model,
        [search_tool()],
        system_prompt="Search first. Cite the file or say you lack evidence.",
        middleware=[
            ToolCallLimitMiddleware(
                tool_name="search_code", run_limit=2, exit_behavior="end"
            )
        ],
    )
    state = agent.invoke({"messages": [("user", question)]}, {"recursion_limit": 10})
    sources = [
        d.metadata["file"]
        for m in state["messages"]
        if m.type == "tool"
        for d in (m.artifact or [])
    ]
    print("Retrieved files", sources)
    print(state["messages"][-1].content)
    if "--live" not in sys.argv:
        assert "billing.py" in sources
