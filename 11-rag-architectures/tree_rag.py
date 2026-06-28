"""Compare RAPTOR (vector tree with summaries) vs Vectorless PageIndex (ToC tree) on sample_repo/."""

import ast
import re
from dataclasses import dataclass
from pathlib import Path

from fastembed import TextEmbedding

ROOT = Path(__file__).resolve().parents[1]
SAMPLE_REPO = ROOT / "sample_repo"
TOKEN_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")


@dataclass
class Node:
    node_id: str
    level: int  # 0 = AST leaf chunk, 1 = file/module summary
    file: str
    symbol: str
    summary: str
    text: str


def build_repo_tree(repo: Path = SAMPLE_REPO) -> tuple[list[Node], dict[str, dict]]:
    """Extract L0 AST leaves and deterministic L1 module summaries (offline stand-in for LLM summaries)."""
    leaves: list[Node] = []
    summaries: list[Node] = []
    toc: dict[str, dict] = {}

    for path in sorted(repo.glob("*.py")):
        src = path.read_text(encoding="utf-8")
        lines = src.splitlines()
        tree = ast.parse(src)
        file_doc = (ast.get_docstring(tree) or path.stem).splitlines()[0]
        children: list[dict] = []
        symbol_briefs: list[str] = []

        for node in tree.body:
            if isinstance(node, ast.ClassDef):
                for child in node.body:
                    if not isinstance(child, ast.FunctionDef):
                        continue
                    qname = f"{node.name}.{child.name}"
                    snippet = "\n".join(lines[child.lineno - 1 : child.end_lineno])
                    doc = (ast.get_docstring(child) or f"Method {qname}").splitlines()[0]
                    nid = f"L0:{path.name}:{qname}"
                    leaves.append(Node(nid, 0, path.name, qname, doc, f"{path.name} {qname}\n{snippet}"))
                    children.append({"node_id": nid, "symbol": qname, "summary": doc})
                    symbol_briefs.append(f"{qname}: {doc}")

        l1_text = f"Module {path.name} summary: {file_doc}. Contains: " + "; ".join(symbol_briefs)
        summaries.append(Node(f"L1:{path.name}", 1, path.name, path.stem, file_doc, l1_text))
        toc[path.name] = {"summary": file_doc, "children": children}

    return leaves + summaries, toc


def raptor_search(model: TextEmbedding, nodes: list[Node], query: str, top_k: int = 3):
    """RAPTOR indexes BOTH L0 leaves and L1 cluster summaries in one vector space."""
    q_vec, *doc_vecs = list(model.embed([query, *(n.text for n in nodes)]))
    scored = [(float(q_vec @ vec), node) for node, vec in zip(nodes, doc_vecs)]
    return sorted(scored, key=lambda pair: -pair[0])[:top_k]


def _tokens(text: str) -> set[str]:
    return {t.lower() for t in TOKEN_RE.findall(text) if len(t) > 2}


def vectorless_pageindex_search(toc: dict[str, dict], leaves_by_id: dict[str, Node], query: str):
    """Offline deterministic ToC navigator (zero embeddings/vector DB; stands in for an LLM tree reasoner)."""
    q_terms = _tokens(query)
    # Step 1: get_structure() — score file-level branches only, pruning irrelevant files.
    branch_scores = []
    for fname, meta in toc.items():
        header = f"{fname} {meta['summary']} " + " ".join(c["symbol"] for c in meta["children"])
        overlap = len(q_terms & _tokens(header))
        branch_scores.append((overlap, fname))
    branch_scores.sort(key=lambda pair: (-pair[0], pair[1]))

    selected_files = [fname for score, fname in branch_scores if score > 0][:2]
    inspected_leaves = sum(len(toc[f]["children"]) for f in selected_files)
    skipped_leaves = len(leaves_by_id) - inspected_leaves

    # Step 2: get_chunk_content(node_id) — pick top leaf(s) only inside selected branches.
    leaf_hits = []
    for fname in selected_files:
        for child in toc[fname]["children"]:
            score = len(q_terms & _tokens(f"{child['symbol']} {child['summary']}"))
            leaf_hits.append((score, child["node_id"]))
    leaf_hits.sort(key=lambda pair: (-pair[0], pair[1]))
    fetched = [leaves_by_id[nid] for score, nid in leaf_hits[:2] if score > 0]
    return selected_files, skipped_leaves, fetched


if __name__ == "__main__":
    all_nodes, toc = build_repo_tree()
    leaves_by_id = {n.node_id: n for n in all_nodes if n.level == 0}
    model = TextEmbedding("sentence-transformers/all-MiniLM-L6-v2", threads=2)

    print(f"Indexed {len(leaves_by_id)} L0 AST leaves + {len(toc)} L1 summaries from sample_repo/\n")

    queries = [
        ("Broad architecture", "Which modules handle authentication, billing seats, and audit logging?"),
        ("Specific leaf lookup", "How does AuthService issue and verify user sessions?"),
        ("Paraphrase (no ToC keyword overlap)", "how long to get money back on a paid subscription"),
    ]

    for label, query in queries:
        print(f"=== {label}: {query!r} ===")
        raptor_hits = raptor_search(model, all_nodes, query, top_k=3)
        print("  RAPTOR (vectors over L0 + L1):", [(n.node_id, round(s, 3)) for s, n in raptor_hits])

        branches, skipped, fetched = vectorless_pageindex_search(toc, leaves_by_id, query)
        fetched_ids = [n.node_id for n in fetched]
        print(f"  PageIndex (0 vectors) branches={branches}, skipped_leaves={skipped}, fetched={fetched_ids}")
        if not fetched:
            print("  -> Deterministic ToC router missed paraphrase; real PageIndex relies on LLM reasoning over summaries.")
        print()
