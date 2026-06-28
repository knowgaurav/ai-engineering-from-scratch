"""AST-derived code graph over sample_repo/ showing GraphRAG strengths and blind spots."""

import ast
from collections import defaultdict, deque
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SAMPLE_REPO = ROOT / "sample_repo"


def build_code_graph(repo: Path = SAMPLE_REPO):
    """Build directed code edges (IMPORTS, DEFINES, CALLS, RAISES) and node snippets."""
    edges: dict[str, list[tuple[str, str]]] = defaultdict(list)
    snippets: dict[str, str] = {}
    method_owners: dict[str, str] = {}
    trees: list[tuple[str, str, ast.Module]] = []

    for path in sorted(repo.glob("*.py")):
        src = path.read_text(encoding="utf-8")
        tree = ast.parse(src)
        trees.append((path.name, src, tree))
        for node in tree.body:
            if isinstance(node, ast.ClassDef):
                for child in node.body:
                    if isinstance(child, ast.FunctionDef):
                        method_owners[child.name] = f"{node.name}.{child.name}"

    for filename, src, tree in trees:
        lines = src.splitlines()
        snippets[filename] = src
        for node in tree.body:
            if isinstance(node, ast.ImportFrom):
                for alias in node.names:
                    edges[filename].append(("IMPORTS", alias.name))
            elif isinstance(node, ast.Assign):
                for target in node.targets:
                    if isinstance(target, ast.Name):
                        edges[filename].append(("DEFINES", target.id))
                        snippets[target.id] = "\n".join(lines[node.lineno - 1 : node.end_lineno])
            elif isinstance(node, ast.ClassDef):
                edges[filename].append(("DEFINES", node.name))
                snippets[node.name] = "\n".join(lines[node.lineno - 1 : node.end_lineno])
                for child in node.body:
                    if not isinstance(child, ast.FunctionDef):
                        continue
                    qname = f"{node.name}.{child.name}"
                    edges[node.name].append(("DEFINES", qname))
                    snippets[qname] = "\n".join(lines[child.lineno - 1 : child.end_lineno])
                    seen_calls, seen_raises = set(), set()
                    for sub in ast.walk(child):
                        if isinstance(sub, ast.Call):
                            callee = (
                                sub.func.attr
                                if isinstance(sub.func, ast.Attribute)
                                else sub.func.id
                                if isinstance(sub.func, ast.Name)
                                else None
                            )
                            target = method_owners.get(callee) if callee else None
                            if target and target != qname and target not in seen_calls:
                                seen_calls.add(target)
                                edges[qname].append(("CALLS", target))
                        elif isinstance(sub, ast.Raise) and isinstance(sub.exc, ast.Call):
                            if isinstance(sub.exc.func, ast.Name):
                                exc_name = sub.exc.func.id
                                if exc_name not in seen_raises:
                                    seen_raises.add(exc_name)
                                    edges[qname].append(("RAISES", exc_name))
    return dict(edges), snippets


def traverse(edges, start: str, depth: int, allowed: set[str]):
    """Breadth-first traversal returning typed paths up to the given hop depth."""
    queue = deque([[(None, start)]])
    seen = {start}
    while queue:
        path = queue.popleft()
        _, node = path[-1]
        if len(path) > 1:
            yield path
        if len(path) - 1 >= depth:
            continue
        for rel, child in edges.get(node, []):
            if rel in allowed and child not in seen:
                seen.add(child)
                queue.append(path + [(rel, child)])


def format_path(path) -> str:
    parts = [path[0][1]]
    for rel, node in path[1:]:
        parts.append(f"-[{rel}]-> {node}")
    return " ".join(parts)


if __name__ == "__main__":
    edges, snippets = build_code_graph()

    print("=== 1. Multi-hop call & exception chain from TaskService.create_task ===")
    for depth in (1, 2):
        found = list(traverse(edges, "TaskService.create_task", depth, {"CALLS", "RAISES"}))
        print(f"Depth {depth} ({len(found)} paths):")
        for path in found:
            print(" ", format_path(path))

    print("\n=== 2. Import query (AST method-chunk blind spot, graph answers directly) ===")
    importers = [
        node
        for node, rels in edges.items()
        if ("IMPORTS", "AuditLog") in rels and ("IMPORTS", "BillingService") in rels
    ]
    print("Files importing both AuditLog and BillingService:", importers)

    print("\n=== 3. GraphRAG behavioral blind spot (edges alone lack constant/branch values) ===")
    quota_edges = [format_path(p) for p in traverse(edges, "BillingService.charge_seat", 1, {"CALLS", "RAISES"})]
    print("Graph edges from BillingService.charge_seat:", quota_edges)
    print("Graph answer alone: knows it calls is_within_quota and raises BillingError, NOT the cap value.")
    print("With attached source snippets:")
    for symbol in ("PLAN_LIMIT", "BillingService.is_within_quota"):
        print(f"  [{symbol}] {snippets[symbol].splitlines()[0]} | {snippets[symbol].splitlines()[-1].strip()}")
