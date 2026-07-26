"""Scripted specialists return immutable observations for a single incident."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass


@dataclass(frozen=True)
class Finding:
    minute: int
    source: str
    detail: str


def investigate(source):
    records = {
        "deploys": (1, "Search service released"),
        "metrics": (4, "Latency increased"),
        "logs": (3, "Search timeouts began"),
    }
    minute, detail = records[source]
    return Finding(minute, source, detail)


def synthesize(findings):
    timeline = sorted(findings, key=lambda f: f.minute)
    for finding in timeline:
        print(finding)
    if timeline[0].source == "deploys":
        return "Review release changes. Timing alone cannot establish causation."
    return "Review earlier events before assessing the release."


if __name__ == "__main__":
    with ThreadPoolExecutor(max_workers=3) as pool:
        findings = list(pool.map(investigate, ["metrics", "logs", "deploys"]))
    print(synthesize(findings))
