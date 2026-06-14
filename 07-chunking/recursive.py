"""Respect function boundaries before splitting lines."""

from chunk_code import SAMPLE_REPO
import sys

sys.path.insert(0, str(SAMPLE_REPO.parent / "06-rag"))
from retrieve import split_recursive

source = (SAMPLE_REPO / "auth.py").read_text()
for separators in ([""], ["\nclass ", "\n    def ", "\n", " "]):
    parts = split_recursive(source, 400, 0, separators)
    assert "".join(parts) == source
    print("Fixed" if separators == [""] else "Recursive", len(parts))
    for i, part in enumerate(parts):
        print(i, len(part), repr(part.strip()[:38]))
