"""Local codebase RAG over sample_repo/ using MiniLM embeddings.

Demonstrates ingestion with line spans, Python-aware recursive splitting at
256/1500/2500 chars, cosine retrieval, optional file-scope filtering, and
grounded refusal when no passage supports the question.
"""

from dataclasses import dataclass
from pathlib import Path
import re

from fastembed import TextEmbedding

REPO = Path(__file__).resolve().parents[1] / "sample_repo"
SEPARATORS = ["\nclass ", "\ndef ", "\n\n", "\n", " "]
MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"


@dataclass
class Chunk:
    path: str
    start_line: int
    end_line: int
    text: str


def split_recursive(text: str, size: int, overlap: int, seps=SEPARATORS) -> list[str]:
    if len(text) <= size:
        return [text]
    sep = next((s for s in seps if s in text), "")
    if not sep:
        step = max(1, size - overlap)
        return [text[i : i + size] for i in range(0, len(text), step)]

    parts = text.split(sep)
    pieces = [parts[0]] + [sep + p for p in parts[1:]]
    chunks, buf = [], ""
    for piece in pieces:
        if len(piece) > size:
            if buf:
                chunks.append(buf)
                buf = ""
            chunks.extend(split_recursive(piece, size, overlap, seps[seps.index(sep) + 1 :]))
        elif len(buf) + len(piece) <= size:
            buf += piece
        else:
            if buf:
                chunks.append(buf)
            tail = buf[-overlap:] if overlap and buf else ""
            buf = (tail + piece) if len(tail) + len(piece) <= size else piece
    if buf:
        chunks.append(buf)
    return chunks


def index_repo(repo: Path, chunk_size: int, overlap: int = 32) -> list[Chunk]:
    indexed: list[Chunk] = []
    for file_path in sorted(repo.glob("*.py")):
        source = file_path.read_text(encoding="utf-8")
        cursor = 0
        for piece in split_recursive(source, chunk_size, overlap):
            pos = source.find(piece, max(0, cursor - overlap))
            if pos == -1:
                pos = source.find(piece)
            start_line = source[: max(pos, 0)].count("\n") + 1
            end_line = start_line + piece.count("\n")
            cursor = max(cursor, pos + len(piece))
            indexed.append(Chunk(file_path.name, start_line, end_line, piece))
    return indexed


def retrieve(
    question: str,
    chunks: list[Chunk],
    vectors,
    encoder: TextEmbedding,
    k: int = 2,
    threshold: float = 0.35,
    file_filter: str | None = None,
):
    q_vec = next(encoder.embed([question]))
    scored = []
    for chunk, vec in zip(chunks, vectors):
        if file_filter and chunk.path != file_filter:
            continue
        score = float(q_vec @ vec)  # FastEmbed vectors are unit-normalized.
        scored.append((score, chunk))
    scored.sort(key=lambda item: -item[0])
    top = scored[:k]
    if not top or top[0][0] < threshold:
        best = top[0][0] if top else 0.0
        return [], f"I could not find that in the codebase. (best sim={best:.2f} < {threshold:.2f})"
    return top, None


def extract_defs(hits: list[tuple[float, Chunk]], only_path: str | None = None) -> list[str]:
    names = []
    for _, chunk in hits:
        if only_path and chunk.path != only_path:
            continue
        for name in re.findall(r"^\s*def\s+([a-zA-Z_]\w*)\s*\(", chunk.text, re.M):
            if name not in names:
                names.append(name)
    return names


if __name__ == "__main__":
    encoder = TextEmbedding(MODEL_NAME)
    print(f"Embedding model: {MODEL_NAME} (local, offline after first download)")

    for size in (256, 1500, 2500):
        chunks = index_repo(REPO, chunk_size=size, overlap=32)
        vectors = list(encoder.embed([c.text for c in chunks]))
        hits, refusal = retrieve(
            "What are the functions inside AuthService?",
            chunks,
            vectors,
            encoder,
            k=2,
        )
        methods = extract_defs(hits, only_path="auth.py")
        chars = sum(len(c.text) for _, c in hits)
        spans = [f"{c.path}:{c.start_line}-{c.end_line} ({s:.2f})" for s, c in hits]
        print(
            f"chunk_size={size:4d} -> {len(chunks):2d} chunks | "
            f"retrieved_chars={chars:4d} | auth_methods={methods} | hits={spans}"
        )

    chunks_1500 = index_repo(REPO, chunk_size=1500, overlap=32)
    vectors_1500 = list(encoder.embed([c.text for c in chunks_1500]))

    hits, refusal = retrieve(
        "What does AuthService do?",
        chunks_1500,
        vectors_1500,
        encoder,
        k=1,
        file_filter="auth.py",
    )
    top_score, top_chunk = hits[0]
    first_doc = next(
        (ln.strip() for ln in top_chunk.text.splitlines() if "Handles user" in ln),
        top_chunk.text.splitlines()[0],
    )
    print(
        f"\nGrounded lookup [auth.py scope]: "
        f"{top_chunk.path}:{top_chunk.start_line}-{top_chunk.end_line} "
        f"(sim={top_score:.2f}) -> {first_doc}"
    )

    hits, refusal = retrieve(
        "How does the app send Slack webhooks?",
        chunks_1500,
        vectors_1500,
        encoder,
        k=2,
        threshold=0.35,
    )
    print(f"Unsupported query -> {refusal}")
