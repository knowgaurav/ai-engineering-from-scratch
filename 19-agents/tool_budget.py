"""Separate model calls from tool limits."""

from agent_loop import run

for model_limit, tool_limit in [(1, 4), (5, 1), (5, 4)]:
    result = run(
        "PLAN_LIMIT", ["missing_config", "PLAN_LIMIT"], model_limit, tool_limit
    )
    print("Model", model_limit, "tools", tool_limit, result)
