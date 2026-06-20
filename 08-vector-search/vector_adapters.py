"""Compare LangChain Chroma and Qdrant retrievers."""

import os

os.environ["ANONYMIZED_TELEMETRY"] = "False"
from langchain_chroma import Chroma
from langchain_qdrant import QdrantVectorStore
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "06-rag"))
from retriever_agent import MiniLM, documents

encoder = MiniLM()
docs = documents()
# Both stores are ephemeral. Keep the encoder, input documents and query fixed.
chroma = Chroma.from_documents(docs, embedding=encoder, collection_name="demo_code")
qdrant = QdrantVectorStore.from_documents(
    docs, embedding=encoder, location=":memory:", collection_name="demo_code"
)
try:
    for store in (chroma, qdrant):
        retriever = store.as_retriever(search_kwargs={"k": 2})
        hits = retriever.invoke("Which service charges for seats?")
        print(type(store).__name__, [hit.metadata["file"] for hit in hits])
        assert len(hits) == 2
finally:
    chroma.delete_collection()
    qdrant.client.close()
