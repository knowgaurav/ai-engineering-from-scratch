"""Keep tool calls paired with their results."""

from thread_memory import Message, before_model_window

history = [
    Message("user", "Use SQLite"),
    Message("assistant", "lookup", "call7"),
    Message("tool", "orders", "call7"),
    Message("user", "thanks"),
    Message("user", "What changed?"),
]
for limit in [2, 3, 4]:
    for trim in (False, True):
        view = before_model_window(history, limit, trim)
        assert sum(m.group_id == "call7" for m in view) in (0, 2)
        print(limit, "trim", trim, [m.content for m in view])
