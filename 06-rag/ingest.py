"""Ingest source files with traceable line ranges."""

from retrieve import REPO, index_repo
from collections import Counter

for width in [256, 1500]:
    chunks = index_repo(REPO, width)
    print(width, Counter(c.path for c in chunks))
    for c in chunks:
        if "def logout" in c.text:
            print(f"logout evidence: {c.path}:{c.start_line}-{c.end_line}", c.text[:90])
    # A citation must let a reviewer find the same passage.
    for c in chunks:
        lines = (REPO / c.path).read_text().splitlines(keepends=True)
        assert c.text in "".join(lines[c.start_line - 1 : c.end_line])
