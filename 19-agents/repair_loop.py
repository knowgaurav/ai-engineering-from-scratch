"""Run only these fixed teaching fixtures. The model cannot supply executable text."""

import difflib
import subprocess
import sys
import tempfile
from pathlib import Path

ORIGINAL = """def average(values):
    return sum(values) / len(values)
"""
CHECK = """
assert average([4, 8]) == 6
assert average([]) is None
"""


def observe(file):
    run = subprocess.run(
        [sys.executable, "-I", str(file)], capture_output=True, text=True, timeout=3
    )
    return "passed" if not run.returncode else run.stderr.strip().splitlines()[-1]


def propose(source, failure):
    if "ZeroDivisionError" not in failure or source != ORIGINAL:
        return None
    return source.replace("    return", "    if not values:\n        return None\n    return")


def repair(path, max_steps=3):
    path.write_text(ORIGINAL + CHECK)
    for _ in range(max_steps):
        observation = observe(path)
        print("Observation:", observation)
        if observation == "passed":
            return "Verified"
        before = path.read_text().removesuffix(CHECK)
        after = propose(before, observation)
        if after is None:
            return "Escalate unrecognized state"
        compile(after, path.name, "exec")
        print(
            "".join(
                difflib.unified_diff(
                    before.splitlines(True),
                    after.splitlines(True),
                    fromfile="old",
                    tofile="new",
                )
            )
        )
        if path.read_text() != before + CHECK:
            return "File changed. Replan."
        path.write_text(after + CHECK)
    return "Stopped without verification"


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as folder:
        print(repair(Path(folder) / "example.py"))
