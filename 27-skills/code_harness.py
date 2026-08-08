"""Modular coding-assistant harness over sample_repo/.

Data flow:
  Config (.yaml vs .env) -> Discovery & Parser -> Index/Retriever Factories
  -> SQLite Session Store -> Scoped Tool Dispatch -> Orchestrator -> CLI REPL

Uses JSON snapshots, an in-memory Qdrant collection and local MiniLM dense embeddings (384 dimensions) plus
BM25 sparse scoring with RRF to demonstrate:
  - Switching between a simulated Chroma baseline and local Qdrant.
  - Exact-identifier hybrid vs dense contrast, persistent SQLite session
    checkpointing (/session, /new_session, /switch), and tool dispatch highlighting
    why naive shell denylists ("rm -rf /") fail compared to explicit allowlists.
"""

from __future__ import annotations

import ast
from collections import Counter
from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
import re
import sqlite3
from tempfile import TemporaryDirectory
import uuid

from fastembed import TextEmbedding

ROOT = Path(__file__).resolve().parent.parent
SAMPLE_REPO = ROOT / "sample_repo"
SKIP_DIRS = {".venv", "venv", "__pycache__", ".git", "node_modules", "dist", "build"}
TEXT_EXTS = {".md", ".txt", ".yaml", ".yml", ".json", ".toml"}
CODE_EXTS = {".py"}
TOKEN_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")

# ── 1. Config layer (committed config.yaml vs secret .env) ───────────────────

DEFAULT_CONFIG = {
    "llm": {"provider": "openai", "model": "gpt-4o-mini"},
    "embeddings": {"model": "sentence-transformers/all-MiniLM-L6-v2", "dims": 384},
    "parser": {"chunk_size": 50, "chunk_overlap": 10},
    "vector_store": {"provider": "chroma", "retrieval_mode": "dense"},
    "collections": {"chroma": "codebase", "qdrant": "codebase_index"},
    "memory": {"summarize_at_tokens": 4000, "keep_last_messages": 20},
}


def load_secrets_status() -> dict[str, str]:
    """Read secrets only from environment (.env), never from config.yaml."""
    return {
        key: ("set" if os.getenv(key) else "unset (offline local store)")
        for key in ("OPENAI_API_KEY", "QDRANT_URL", "QDRANT_API_KEY")
    }


# ── 2. Discovery & Parser layer (AST top-level blocks + sliding fallback) ────

@dataclass
class ParsedChunk:
    chunk_id: str
    name: str
    kind: str  # "class" | "function" | "block"
    content: str
    source: str
    start_line: int
    end_line: int


def get_source_files(repo_path: Path, skip_dirs: set[str] = SKIP_DIRS) -> list[Path]:
    """Walk repo recursively while skipping virtualenvs, caches and build dirs."""
    allowed = CODE_EXTS | TEXT_EXTS
    return sorted(
        p for p in repo_path.rglob("*")
        if p.is_file() and p.suffix.lower() in allowed and not (set(p.parts) & skip_dirs)
    )


def _sliding_window(lines: list[str], source: str, size: int, overlap: int) -> list[ParsedChunk]:
    step = max(1, size - overlap)
    chunks: list[ParsedChunk] = []
    for i, start in enumerate(range(0, len(lines), step)):
        end = min(start + size, len(lines))
        text = "\n".join(lines[start:end]).strip()
        if text:
            chunks.append(ParsedChunk(
                chunk_id=f"{source}::chunk_{i}::{start + 1}",
                name=f"chunk_{i}",
                kind="block",
                content=text,
                source=source,
                start_line=start + 1,
                end_line=end,
            ))
        if end == len(lines):
            break
    return chunks


def parse_file(filepath: Path, root: Path, chunk_size: int = 50, overlap: int = 10) -> list[ParsedChunk]:
    """Route code files to AST top-level extraction; text or empty-AST files to sliding window."""
    rel = str(filepath.relative_to(root))
    text = filepath.read_text(encoding="utf-8", errors="ignore")
    lines = text.splitlines()
    if not lines:
        raise ValueError(f"Empty file: {rel}")

    if filepath.suffix.lower() in TEXT_EXTS:
        return _sliding_window(lines, rel, chunk_size, overlap)

    tree = ast.parse(text)
    chunks: list[ParsedChunk] = []
    for node in tree.body:
        if isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            kind = "class" if isinstance(node, ast.ClassDef) else "function"
            start, end = node.lineno, node.end_lineno or node.lineno
            chunks.append(ParsedChunk(
                chunk_id=f"{rel}::{node.name}::{start}",
                name=node.name,
                kind=kind,
                content="\n".join(lines[start - 1 : end]),
                source=rel,
                start_line=start,
                end_line=end,
            ))
    if not chunks:
        return _sliding_window(lines, rel, chunk_size, overlap)
    return chunks


# ── 3. Local Vector Store & Indexer/Retriever Factories ──────────────────────

def _tokenize(text: str) -> list[str]:
    return [t.lower() for t in TOKEN_RE.findall(text)]


def _cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a)) or 1.0
    nb = math.sqrt(sum(y * y for y in b)) or 1.0
    return dot / (na * nb)


class LocalVectorStore:
    """JSON embedding cache and a pure Python baseline. The Chroma branch is simulated."""

    def __init__(self, provider: str, collection: str, persist_dir: Path, embedder: TextEmbedding):
        self.provider = provider
        self.collection = collection
        self.path = persist_dir / f"{provider}_{collection}.json"
        self.embedder = embedder
        self.records: list[dict] = []
        if self.path.exists():
            self.records = json.loads(self.path.read_text(encoding="utf-8"))

    def count(self) -> int:
        return len(self.records)

    def upsert(self, chunks: list[ParsedChunk], *, replace_sources=()) -> int:
        """Refresh whole changed files, dropping symbols which disappeared or moved."""
        vectors = [v.tolist() for v in self.embedder.embed([c.content for c in chunks])] if chunks else []
        by_id = {r["id"]: r for r in self.records if r["source"] not in replace_sources}
        for chunk, vec in zip(chunks, vectors):
            by_id[chunk.chunk_id] = {
                "id": chunk.chunk_id,
                "name": chunk.name,
                "kind": chunk.kind,
                "source": chunk.source,
                "start_line": chunk.start_line,
                "end_line": chunk.end_line,
                "content": chunk.content,
                "vector": vec,
            }
        updated = list(by_id.values())
        staging = self.path.with_suffix(".tmp")
        staging.write_text(json.dumps(updated), encoding="utf-8")
        staging.replace(self.path)  # One writer. Readers see an old or a new snapshot.
        self.records = updated
        return len(self.records)

    def _dense_rank(self, query: str) -> list[tuple[str, float]]:
        qvec = next(self.embedder.embed([query])).tolist()
        scored = [(r["id"], _cosine(qvec, r["vector"])) for r in self.records]
        return sorted(scored, key=lambda x: x[1], reverse=True)

    def _sparse_bm25_rank(self, query: str) -> list[tuple[str, float]]:
        q_terms = _tokenize(query)
        docs = {r["id"]: _tokenize(r["content"]) for r in self.records}
        n = len(docs) or 1
        avg_len = sum(len(toks) for toks in docs.values()) / n
        df = Counter(term for toks in docs.values() for term in set(toks))
        scored: list[tuple[str, float]] = []
        for doc_id, toks in docs.items():
            tf = Counter(toks)
            score = 0.0
            for term in q_terms:
                if tf[term] == 0:
                    continue
                idf = math.log(1 + (n - df[term] + 0.5) / (df[term] + 0.5))
                denom = tf[term] + 1.5 * (1 - 0.75 + 0.75 * len(toks) / (avg_len or 1))
                score += idf * (tf[term] * 2.5) / denom
            if score > 0:
                scored.append((doc_id, score))
        return sorted(scored, key=lambda x: x[1], reverse=True)

    def search(self, query: str, mode: str = "dense", k: int = 3) -> list[tuple[dict, float]]:
        by_id = {r["id"]: r for r in self.records}
        if mode == "dense":
            ranked = [(cid, s) for cid, s in self._dense_rank(query) if s >= 0.25]
        elif mode == "sparse":
            ranked = self._sparse_bm25_rank(query)
        elif mode == "hybrid":
            rrf: dict[str, float] = {}
            for channel in (self._dense_rank(query)[:10], self._sparse_bm25_rank(query)[:10]):
                for rank, (cid, _) in enumerate(channel, start=1):
                    rrf[cid] = rrf.get(cid, 0.0) + 1.0 / (60 + rank)
            ranked = sorted(rrf.items(), key=lambda x: x[1], reverse=True)
        else:
            raise ValueError(f"Unknown retrieval mode: {mode}")
        return [(by_id[cid], round(score, 4)) for cid, score in ranked[:k]]


def build_indexer(config: dict, persist_dir: Path, embedder: TextEmbedding):
    """Indexer factory: selects provider & skips re-indexing when collection has points."""
    provider = config["vector_store"]["provider"]
    collection = config["collections"][provider]

    def index_codebase(repo_path: Path) -> tuple[LocalVectorStore, bool]:
        store = LocalVectorStore(provider, collection, persist_dir, embedder)
        if store.count() > 0:
            return store, False
        chunks: list[ParsedChunk] = []
        for path in get_source_files(repo_path):
            chunks.extend(parse_file(
                path, repo_path,
                chunk_size=config["parser"]["chunk_size"],
                overlap=config["parser"]["chunk_overlap"],
            ))
        store.upsert(chunks)
        return store, True

    return index_codebase


def qdrant_search(store, mode):
    """Build a real, in-memory Qdrant snapshot from cached vectors and BM25 weights."""
    from qdrant_client import QdrantClient, models

    client = QdrantClient(":memory:")
    rows = store.records
    docs = [Counter(_tokenize(row["content"])) for row in rows]
    df = Counter(term for doc in docs for term in doc)
    vocabulary = {term: i for i, term in enumerate(sorted(df))}
    avg = sum(sum(doc.values()) for doc in docs) / len(docs)

    def sparse(weights):
        terms = sorted(weights.keys() & vocabulary.keys())
        return models.SparseVector(indices=[vocabulary[t] for t in terms],
                                   values=[weights[t] for t in terms])

    def bm25(doc):
        length_penalty = 1.5 * (0.25 + 0.75 * sum(doc.values()) / avg)
        return sparse({
            term: math.log1p((len(docs) - df[term] + 0.5) / (df[term] + 0.5))
            * tf * 2.5 / (tf + length_penalty)
            for term, tf in doc.items()
        })

    client.create_collection(
        store.collection,
        vectors_config={"dense": models.VectorParams(
            size=len(rows[0]["vector"]), distance=models.Distance.COSINE)},
        sparse_vectors_config={"terms": models.SparseVectorParams()},
    )
    client.upsert(store.collection, points=[
        models.PointStruct(id=i, vector={"dense": row["vector"], "terms": bm25(docs[i])},
                           payload={k: v for k, v in row.items() if k != "vector"})
        for i, row in enumerate(rows)
    ])

    def retrieve(query, k=3):
        if mode not in {"dense", "sparse", "hybrid"}:
            raise ValueError(mode)
        channels = {}
        if mode != "sparse":
            channels["dense"] = next(store.embedder.embed([query])).tolist()
        terms = sparse(Counter(_tokenize(query)))
        if mode != "dense" and terms.indices:
            channels["terms"] = terms
        if not channels:
            return []
        if len(channels) == 1:
            name, vector = next(iter(channels.items()))
            result = client.query_points(store.collection, query=vector, using=name, limit=k)
        else:
            result = client.query_points(
                store.collection,
                prefetch=[models.Prefetch(query=v, using=name, limit=max(k, 10))
                          for name, v in channels.items()],
                query=models.FusionQuery(fusion=models.Fusion.RRF), limit=k,
            )
        return [(hit.payload, round(hit.score, 4)) for hit in result.points]

    return retrieve


def build_retriever(config: dict, store: LocalVectorStore):
    """Retriever factory: Chroma serves dense; Qdrant serves dense, sparse or hybrid."""
    provider = config["vector_store"]["provider"]
    mode = "dense" if provider == "chroma" else config["vector_store"]["retrieval_mode"]

    if provider == "qdrant":
        return qdrant_search(store, mode), f"qdrant-local/{mode}"

    def retrieve(query: str, k: int = 3) -> list[tuple[dict, float]]:
        return store.search(query, mode=mode, k=k)

    return retrieve, f"{provider}-simulation/{mode}"


# ── 4. SQLite Session State (current_session + thread checkpoints) ────

class SessionStore:
    """Persist active session ID and per-thread turns in SQLite across restarts."""

    def __init__(self, state_dir: Path):
        self.state_dir = state_dir
        self.state_dir.mkdir(parents=True, exist_ok=True)
        self.session_file = self.state_dir / "current_session"
        self.db_path = self.state_dir / "memory.db"
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                "CREATE TABLE IF NOT EXISTS turns "
                "(id INTEGER PRIMARY KEY AUTOINCREMENT, session_id TEXT, role TEXT, content TEXT)"
            )

    def current_session(self) -> str:
        if self.session_file.exists():
            sid = self.session_file.read_text(encoding="utf-8").strip()
            if sid:
                return sid
        return self.new_session()

    def new_session(self) -> str:
        sid = f"sess-{uuid.uuid4().hex[:8]}"
        self.session_file.write_text(sid, encoding="utf-8")
        return sid

    def switch_session(self, session_id: str) -> str:
        self.session_file.write_text(session_id.strip(), encoding="utf-8")
        return session_id.strip()

    def append(self, session_id: str, role: str, content: str) -> None:
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                "INSERT INTO turns (session_id, role, content) VALUES (?, ?, ?)",
                (session_id, role, content),
            )

    def history(self, session_id: str) -> list[tuple[str, str]]:
        with sqlite3.connect(self.db_path) as conn:
            rows = conn.execute(
                "SELECT role, content FROM turns WHERE session_id = ? ORDER BY id",
                (session_id,),
            ).fetchall()
        return [(r[0], r[1]) for r in rows]


# ── 5. Tool dispatch and permissions ─────────────────────────────────

NAIVE_DENYLIST = {"rm -rf /", "mkfs", "dd if=", ":(){:|:&};:"}
SAFE_CMD_ALLOWLIST = {"ls", "pwd", "wc", "git status"}


class ToolDispatcher:
    """Dispatches retrieval, scoped file reads and policy-checked command dry-runs."""

    def __init__(self, repo_root: Path, search_tool):
        self.repo_root = repo_root.resolve()
        self.search_tool = search_tool

    def read_file(self, rel_path: str, max_lines: int = 6) -> str:
        target = (self.repo_root / rel_path).resolve()
        if self.repo_root not in target.parents or not target.is_file():
            raise PermissionError(f"Denied read outside repo root: {rel_path}")
        lines = target.read_text(encoding="utf-8").splitlines()[:max_lines]
        return f"{rel_path} ({len(lines)} lines shown): " + " | ".join(lines[:2])

    @staticmethod
    def check_shell_command(command: str, mode: str = "allowlist") -> tuple[bool, str]:
        """Dry-run policy check contrasting a naive denylist vs strict allowlist."""
        normalized = " ".join(command.strip().split())
        if mode == "naive_denylist":
            if any(pat in normalized for pat in NAIVE_DENYLIST):
                return False, f"BLOCKED by naive denylist: {normalized}"
            return True, f"ALLOWED by naive denylist (DANGER if destructive!): {normalized}"
        head = normalized if normalized in SAFE_CMD_ALLOWLIST else normalized.split(" ")[0]
        if head in SAFE_CMD_ALLOWLIST:
            return True, f"ALLOWED by allowlist (dry-run): {normalized}"
        return False, f"BLOCKED by allowlist: {normalized}"


# ── 6. Orchestrator & CLI layer ──────────────────────────────────────────────

class CodebaseOrchestrator:
    """Orchestrator calls tools & session store—never parser or DB internals directly."""

    def __init__(self, dispatcher: ToolDispatcher, sessions: SessionStore, inspector_fn, backend_label: str):
        self.dispatcher = dispatcher
        self.sessions = sessions
        self.inspector_fn = inspector_fn
        self.backend_label = backend_label

    def handle_command(self, line: str) -> str:
        cmd, _, arg = line.strip().partition(" ")
        sid = self.sessions.current_session()
        if cmd == "/session":
            return f"session={sid} turns={len(self.sessions.history(sid))}"
        if cmd == "/new_session":
            return f"switched to new session={self.sessions.new_session()}"
        if cmd == "/switch" and arg.strip():
            target = self.sessions.switch_session(arg.strip())
            return f"switched to session={target} turns={len(self.sessions.history(target))}"
        if cmd == "/show_index":
            rows = self.inspector_fn()
            return f"[{self.backend_label}] {len(rows)} chunks: " + ", ".join(rows[:5])
        if cmd == "/read" and arg.strip():
            try:
                reply = self.dispatcher.read_file(arg.strip())
            except PermissionError as err:
                reply = f"ERROR: {err}"
            self.sessions.append(sid, "user", line)
            self.sessions.append(sid, "assistant", reply)
            return reply
        if cmd == "/ask" and arg.strip():
            hits = self.dispatcher.search_tool(arg.strip())
            if not hits:
                reply = f"[{self.backend_label}] No matching symbol found for: {arg.strip()}"
            else:
                top, score = hits[0]
                reply = (
                    f"[{self.backend_label}] top={top['source']}:{top['start_line']}-{top['end_line']} "
                    f"symbol={top['name']} ({top['kind']}) score={score}"
                )
            self.sessions.append(sid, "user", line)
            self.sessions.append(sid, "assistant", reply)
            return reply
        return f"ERROR: unknown or incomplete command '{line}'"


def run_demo() -> None:
    print("Secrets (.env boundary):", load_secrets_status())
    embedder = TextEmbedding("sentence-transformers/all-MiniLM-L6-v2")

    with TemporaryDirectory() as tmp:
        persist = Path(tmp) / "store"
        persist.mkdir()
        state_dir = Path(tmp) / "memory"

        # 1. Skip-dir filtering & AST sliding-window fallback
        extra_repo = Path(tmp) / "extra"
        (extra_repo / ".venv").mkdir(parents=True)
        (extra_repo / ".venv" / "ignored.py").write_text("def skip(): pass\n", encoding="utf-8")
        (extra_repo / "imports_only.py").write_text("import os\nimport json\n", encoding="utf-8")
        (extra_repo / "config.yaml").write_text("vector_store:\n  provider: qdrant\n", encoding="utf-8")
        discovered = get_source_files(extra_repo)
        assert all(".venv" not in p.parts for p in discovered)
        for fp in discovered:
            print(f"Fallback parse {fp.name}: {[f'{c.kind}:{c.name}' for c in parse_file(fp, extra_repo)]}")

        # 2. Simulated Chroma startup skip-reindex guard & dense baseline
        cfg = json.loads(json.dumps(DEFAULT_CONFIG))
        store, reindexed_1 = build_indexer(cfg, persist, embedder)(SAMPLE_REPO)
        _, reindexed_2 = build_indexer(cfg, persist, embedder)(SAMPLE_REPO)
        assert reindexed_1 is True and reindexed_2 is False
        print(f"\nChroma-style startup check (JSON simulation): first_run_indexed={reindexed_1}, second_run_indexed={reindexed_2}, chunks={store.count()}")

        sessions = SessionStore(state_dir)
        d_retriever, d_label = build_retriever(cfg, store)
        d_orch = CodebaseOrchestrator(
            ToolDispatcher(SAMPLE_REPO, d_retriever),
            sessions,
            lambda: [f"{r['source']}::{r['name']}" for r in store.records],
            d_label,
        )
        first_sid = sessions.current_session()
        print(d_orch.handle_command("/show_index"))
        print(d_orch.handle_command("/ask AuditEventType.PERMISSION_DENIED"))
        print(d_orch.handle_command("/read audit.py"))

        # 3. Config-only swap to Qdrant hybrid + simulated CLI restart preserving SQLite session
        cfg["vector_store"] = {"provider": "qdrant", "retrieval_mode": "hybrid"}
        q_store, q_reindexed = build_indexer(cfg, persist, embedder)(SAMPLE_REPO)
        q_retriever, q_label = build_retriever(cfg, q_store)
        restarted_sessions = SessionStore(state_dir)  # fresh object simulating process restart
        q_orch = CodebaseOrchestrator(
            ToolDispatcher(SAMPLE_REPO, q_retriever),
            restarted_sessions,
            lambda: [f"{r['source']}::{r['name']}" for r in q_store.records],
            q_label,
        )
        print(f"\nAfter restart + config swap -> {q_label} (indexed={q_reindexed}, chunks={q_store.count()})")
        print("Resumed:", q_orch.handle_command("/session"))
        print(q_orch.handle_command("/ask AuditEventType.PERMISSION_DENIED"))
        print(q_orch.handle_command("/new_session"))
        print("Isolated new session:", q_orch.handle_command("/session"))
        print(q_orch.handle_command(f"/switch {first_sid}"))

        # 4. Tool dispatch failure & naive-denylist bypass demonstration (dry-run only)
        print("\nFailure & safety checks:")
        print(" ", q_orch.handle_command("/read ../README.md"))
        print(" ", q_orch.handle_command("/unknown_cmd"))
        for cmd in ("rm -rf /", "rm -f auth.py"):
            _, naive_msg = ToolDispatcher.check_shell_command(cmd, mode="naive_denylist")
            _, allow_msg = ToolDispatcher.check_shell_command(cmd, mode="allowlist")
            print(f"  [{cmd}] {naive_msg} || {allow_msg}")


if __name__ == "__main__":
    run_demo()
