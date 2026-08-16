"""Compare summed work with elapsed latency."""

from trace_cost import TRACE_SPANS

spans = sorted((s[4], s[5]) for s in TRACE_SPANS)
work = sum(end - start for start, end in spans)
covered = 0
last = spans[0][0]
for start, end in spans:
    covered += max(0, end - max(start, last))
    last = max(last, end)
print("Work", work, "wall time", last - spans[0][0], "overlap", work - covered, "ms")
