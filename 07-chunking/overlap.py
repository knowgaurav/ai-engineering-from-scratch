"""Measure how overlap rescues split definitions."""

from chunk_code import SAMPLE_REPO, windows

source = (SAMPLE_REPO / "billing.py").read_text()
start = source.index("@staticmethod")
end = source.index("return 0 <=") + len("return 0 <= active_seats <= PLAN_LIMIT")
for overlap in (0, 64, 128, 192):
    items = list(windows(source, 256, overlap))
    entire = [pos for pos, chunk in items if pos <= start and pos + len(chunk) >= end]
    print(
        overlap,
        "complete windows",
        entire,
        "extra characters",
        sum(len(s) for _, s in items) - len(source),
    )
