"""Reopen a persistent Chroma collection."""

import os

os.environ["ANONYMIZED_TELEMETRY"] = "False"
from tempfile import TemporaryDirectory
from contextlib import closing
import chromadb
from fastembed import TextEmbedding
from pathlib import Path

model = TextEmbedding("sentence-transformers/all-MiniLM-L6-v2", threads=2)
files = sorted((Path(__file__).resolve().parents[1] / "sample_repo").glob("*.py"))
docs = [f.read_text() for f in files]


def collection(client):
    return client.get_or_create_collection("symbols", embedding_function=None)


with TemporaryDirectory() as folder:
    with closing(chromadb.PersistentClient(path=folder)) as client:
        db = collection(client)
        db.upsert(
            ids=[p.name for p in files],
            documents=docs,
            embeddings=[v.tolist() for v in model.embed(docs)],
        )
        print("Indexed", db.count())
    with closing(chromadb.PersistentClient(path=folder)) as client:
        db = collection(client)
        q = next(model.embed(["Which service handles seat charges and refunds?"]))
        hits = db.query(query_embeddings=[q.tolist()], n_results=2)
        print("Reopened", db.count(), hits["ids"][0])
        assert db.count() == len(files)
