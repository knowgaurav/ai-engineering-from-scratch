"""Parse incomplete edits and recover symbol spans."""

from tree_sitter import Language, Parser
import tree_sitter_python
from chunk_code import SAMPLE_REPO

parser = Parser(Language(tree_sitter_python.language()))


def symbols(node):
    if node.type in {"function_definition", "class_definition"}:
        name = node.child_by_field_name("name").text.decode()
        span = node.parent if node.parent.type == "decorated_definition" else node
        yield name, span.start_point.row + 1, span.end_point.row + 1
    for child in node.named_children:
        yield from symbols(child)


source = (SAMPLE_REPO / "billing.py").read_bytes()
for data in [source, source + b"\ndef unfinished("]:
    root = parser.parse(data).root_node
    print("Syntax errors:", root.has_error, "symbols:", list(symbols(root)))
    print("Hold previous index" if root.has_error else "Ready to index")
