"""Deterministic agent loop with explicit model-call and tool-call caps."""

from pathlib import Path

REPO = Path(__file__).resolve().parents[1] / "sample_repo"


def search_codebase(query: str) -> list[str]:
    hits = []
    for path in sorted(REPO.glob("*.py")):
        if query in path.read_text(encoding="utf-8"):
            hits.append(path.name)
    return hits


def read_file(name: str) -> str:
    return (REPO / name).read_text(encoding="utf-8")


def choose(state: dict, target: str) -> tuple[str, str]:
    if state["matches"]:
        return "read_file", state["matches"][0]
    for query in state["plan"]:
        if query not in state["tried"]:
            return "search_codebase", query
    return "stop", "I could not find that in the codebase."


def run(goal: str, plan: list[str], max_model_calls: int, max_tool_calls: int) -> str:
    state = {"matches": [], "tried": [], "plan": plan}
    model_calls = 0
    tool_calls = 0

    while model_calls < max_model_calls:
        model_calls += 1
        action, value = choose(state, goal)
        print(f"  step={model_calls} action={action} arg={value!r}")
        if action == "stop":
            return value
        if tool_calls >= max_tool_calls:
            return f"ToolCallLimit reached ({max_tool_calls}) before answering {goal!r}"
        tool_calls += 1
        if action == "search_codebase":
            state["tried"].append(value)
            state["matches"] = search_codebase(value)
        elif action == "read_file":
            source = read_file(value)
            for lineno, line in enumerate(source.splitlines(), 1):
                if f"{goal} =" in line:
                    return f"Verified at {value}:{lineno}: {line.strip()}"
            return f"Definition for {goal} missing in {value}"
    return f"ModelCallLimit reached ({max_model_calls}) before answering {goal!r}"


if __name__ == "__main__":
    print("Run 1 (tight model cap=2):")
    print(" ->", run("PLAN_LIMIT", ["seat ceiling", "PLAN_LIMIT"], max_model_calls=2, max_tool_calls=3))
    print("Run 2 (sufficient cap=3):")
    print(" ->", run("PLAN_LIMIT", ["seat ceiling", "PLAN_LIMIT"], max_model_calls=3, max_tool_calls=3))
    print("Run 3 (missing symbol hits tool cap=2 instead of looping):")
    print(
        " ->",
        run(
            "SLACK_WEBHOOK",
            ["slack", "webhook", "SLACK_WEBHOOK"],
            max_model_calls=5,
            max_tool_calls=2,
        ),
    )
