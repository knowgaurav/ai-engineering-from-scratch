"""Compare overlapping character windows with AST symbol chunks on sample_repo/."""

import ast
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SAMPLE_REPO = ROOT / "sample_repo"


def windows(text: str, size: int, overlap: int):
    if not 0 <= overlap < size:
        raise ValueError("Require 0 <= overlap < size")
    for start in range(0, len(text), size - overlap):
        yield start, text[start : start + size]
        if start + size >= len(text):
            break


def ast_chunks(source: str, rel_path: str, granularity: str = "method") -> list[dict]:
    """Extract syntax-complete Python chunks without importing the target module."""
    lines = source.splitlines()
    tree = ast.parse(source)
    chunks: list[dict] = []

    for node in tree.body:
        if isinstance(node, ast.Assign):
            names = [t.id for t in node.targets if isinstance(t, ast.Name)]
            if names:
                text = "\n".join(lines[node.lineno - 1 : node.end_lineno])
                chunks.append(
                    {
                        "id": f"{rel_path}:{node.lineno}-{node.end_lineno} {names[0]}",
                        "kind": "constant",
                        "symbol": names[0],
                        "decorators": [],
                        "text": f"# {rel_path} constant {names[0]}\n{text}",
                    }
                )
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            decs = [ast.unparse(d) for d in node.decorator_list]
            first = node.decorator_list[0].lineno if node.decorator_list else node.lineno
            text = "\n".join(lines[first - 1 : node.end_lineno])
            chunks.append(
                {
                    "id": f"{rel_path}:{first}-{node.end_lineno} {node.name}",
                    "kind": "function",
                    "symbol": node.name,
                    "decorators": decs,
                    "text": f"# {rel_path} function {node.name}\n{text}",
                }
            )
        elif isinstance(node, ast.ClassDef):
            first = node.decorator_list[0].lineno if node.decorator_list else node.lineno
            if granularity == "class":
                text = "\n".join(lines[first - 1 : node.end_lineno])
                chunks.append(
                    {
                        "id": f"{rel_path}:{first}-{node.end_lineno} {node.name}",
                        "kind": "class",
                        "symbol": node.name,
                        "decorators": [ast.unparse(d) for d in node.decorator_list],
                        "text": f"# {rel_path} class {node.name}\n{text}",
                    }
                )
            else:
                methods = [
                    child
                    for child in node.body
                    if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef))
                ]
                if not methods:
                    text = "\n".join(lines[first - 1 : node.end_lineno])
                    chunks.append(
                        {
                            "id": f"{rel_path}:{first}-{node.end_lineno} {node.name}",
                            "kind": "class",
                            "symbol": node.name,
                            "decorators": [],
                            "text": f"# {rel_path} class {node.name}\n{text}",
                        }
                    )
                for method in methods:
                    decs = [ast.unparse(d) for d in method.decorator_list]
                    m_first = method.decorator_list[0].lineno if method.decorator_list else method.lineno
                    body = "\n".join(lines[m_first - 1 : method.end_lineno])
                    symbol = f"{node.name}.{method.name}"
                    chunks.append(
                        {
                            "id": f"{rel_path}:{m_first}-{method.end_lineno} {symbol}",
                            "kind": "method",
                            "symbol": symbol,
                            "decorators": decs,
                            "text": f"# {rel_path} class {node.name} method {method.name}\n{body}",
                        }
                    )
    return chunks


def load_ast_repo(repo: Path = SAMPLE_REPO, granularity: str = "method") -> list[dict]:
    items: list[dict] = []
    for path in sorted(repo.glob("*.py")):
        items.extend(ast_chunks(path.read_text(encoding="utf-8"), path.name, granularity))
    return items


if __name__ == "__main__":
    billing_src = (SAMPLE_REPO / "billing.py").read_text(encoding="utf-8")
    win_list = list(windows(billing_src, size=256, overlap=32))
    print(f"=== Character windows on billing.py (size=256, overlap=32): {len(win_list)} chunks ===")
    for idx, (offset, chunk) in enumerate(win_list, 1):
        has_dec = "@staticmethod" in chunk
        has_def = "def is_within_quota" in chunk
        note = "  <-- decorator split from def!" if has_dec != has_def else ""
        first_line = chunk.strip().splitlines()[0] if chunk.strip() else ""
        print(f"  win {idx} (char {offset:>3}): {first_line[:52]!r}{note}")

    print("\n=== AST class-level chunks across sample_repo/ ===")
    class_chunks = load_ast_repo(granularity="class")
    print(f"  Total class/constant chunks: {len(class_chunks)}")
    for item in class_chunks:
        print(f"  {item['id']} ({len(item['text'])} chars)")

    print("\n=== AST method-level chunks with decorators & class context ===")
    method_chunks = load_ast_repo(granularity="method")
    print(f"  Total method/class/constant chunks: {len(method_chunks)}")
    for item in method_chunks:
        dec = f" decorators={item['decorators']}" if item["decorators"] else ""
        print(f"  {item['id']}{dec}")
