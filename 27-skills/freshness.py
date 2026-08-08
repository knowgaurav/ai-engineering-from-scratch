"""Replace moved symbols and remove deleted chunks."""

from portfolio import refresh, debounce, LocalVectorStore, TextEmbedding
from tempfile import TemporaryDirectory
from pathlib import Path

with TemporaryDirectory() as temp:
    root = Path(temp)
    index = LocalVectorStore(
        "demo",
        "symbols",
        root,
        TextEmbedding("sentence-transformers/all-MiniLM-L6-v2", threads=2),
    )
    path = root / "quota.py"
    for text in ["def old_limit(): return 5", "\n\ndef current_limit(): return 10", ""]:
        if text:
            path.write_text(text)
        else:
            path.unlink()
        for t, name in debounce([(0, path.name), (3, path.name)]):
            refresh(index, root, [name])
            print(t, [r["id"] for r in index.records])
    assert index.count() == 0
