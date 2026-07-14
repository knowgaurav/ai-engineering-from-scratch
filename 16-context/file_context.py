"""Load only the requested function from disk."""

import ast
from pathlib import Path

file = Path(__file__).resolve().parents[1] / "sample_repo/billing.py"
source = file.read_text()


def excerpt(name):
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.FunctionDef) and node.name == name:
            start = min([node.lineno] + [d.lineno for d in node.decorator_list])
            return f"{file.name}:{start}-{node.end_lineno}\n" + "\n".join(
                source.splitlines()[start - 1 : node.end_lineno]
            )
    return "Unknown symbol"


for name in ["is_within_quota", "refund_currency"]:
    preview = excerpt(name)
    print(len(preview), "vs", len(source), preview, sep="\n")
