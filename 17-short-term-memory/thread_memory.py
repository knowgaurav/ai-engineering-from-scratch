"""Compare RAM vs SQLite persistence, thread/user isolation, trimming and sliding windows.

Short-term memory strategies:
1. In-RAM list loses all turns on process restart; SQLite survives restart.
2. Composite (user_id, thread_id) keys isolate threads and users.
3. Message trimming removes low-signal acknowledgements (0 LLM calls) so a
   fixed sliding window keeps earlier task decisions instead of evicting them.
4. Atomic unit trimming avoids splitting a tool result from its tool call.
"""

from dataclasses import dataclass
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory

LOW_SIGNAL = {"ok", "okay", "thanks", "thanks!", "got it", "cool", "sounds good"}


@dataclass(frozen=True)
class Message:
    role: str
    content: str
    group_id: str | None = None  # Keeps tool_call + tool_result paired atomically.


class RamHistory:
    def __init__(self):
        self._threads: dict[tuple[str, str], list[Message]] = {}

    def append(self, user: str, thread: str, msg: Message) -> None:
        self._threads.setdefault((user, thread), []).append(msg)

    def load(self, user: str, thread: str) -> list[Message]:
        return list(self._threads.get((user, thread), []))


class SqliteThreadStore:
    """Durable thread-scoped short-term memory (models SqliteSaver checkpointer)."""

    def __init__(self, path: Path):
        self.db = sqlite3.connect(path)
        self.db.execute(
            """CREATE TABLE IF NOT EXISTS history (
                   id INTEGER PRIMARY KEY AUTOINCREMENT,
                   user_id TEXT NOT NULL,
                   thread_id TEXT NOT NULL,
                   role TEXT NOT NULL,
                   content TEXT NOT NULL,
                   group_id TEXT
               )"""
        )
        self.db.commit()

    def append(self, user: str, thread: str, msg: Message) -> None:
        self.db.execute(
            "INSERT INTO history(user_id, thread_id, role, content, group_id) VALUES (?,?,?,?,?)",
            (user, thread, msg.role, msg.content, msg.group_id),
        )
        self.db.commit()

    def load(self, user: str, thread: str) -> list[Message]:
        rows = self.db.execute(
            """SELECT role, content, group_id FROM history
               WHERE user_id=? AND thread_id=? ORDER BY id ASC""",
            (user, thread),
        ).fetchall()
        return [Message(role, content, group_id) for role, content, group_id in rows]

    def close(self) -> None:
        self.db.close()


def before_model_window(messages: list[Message], limit: int, trim_noise: bool = False) -> list[Message]:
    """Middleware hook executed before each model call.

    Groups paired tool_call/tool_result messages so trimming never orphans a tool output.
    """
    filtered = [
        m for m in messages
        if not (trim_noise and m.role == "user" and m.content.strip().lower() in LOW_SIGNAL)
    ]
    # Bundle consecutive messages sharing a non-None group_id into atomic units.
    units: list[list[Message]] = []
    for msg in filtered:
        if msg.group_id and units and units[-1][0].group_id == msg.group_id:
            units[-1].append(msg)
        else:
            units.append([msg])

    kept: list[Message] = []
    for unit in reversed(units):
        if len(kept) + len(unit) > limit:
            break
        kept = unit + kept
    return kept


if __name__ == "__main__":
    with TemporaryDirectory() as folder:
        db_path = Path(folder) / "stm_threads.db"

        # Session 1: write turns to both RAM and SQLite across two threads.
        ram = RamHistory()
        store = SqliteThreadStore(db_path)

        thread_a_turns = [
            Message("user", "Build billing service in Python with SQLite."),
            Message("assistant", "Using Python + SQLite for billing."),
            Message("user", "ok"),
            Message("assistant", "Tool call: check_schema('billing')", group_id="call-1"),
            Message("tool", "Schema billing.sql verified (3 tables)", group_id="call-1"),
            Message("user", "thanks!"),
        ]
        for msg in thread_a_turns:
            ram.append("u1", "thread-a", msg)
            store.append("u1", "thread-a", msg)

        thread_b_msg = Message("user", "Build gateway service in Go.")
        ram.append("u1", "thread-b", thread_b_msg)
        store.append("u1", "thread-b", thread_b_msg)

        print("Before restart -> RAM u1/thread-a:", len(ram.load("u1", "thread-a")),
              "| SQLite u1/thread-a:", len(store.load("u1", "thread-a")))

        # Simulate process restart: RAM resets, SQLite reopens from disk.
        store.close()
        ram = RamHistory()
        store = SqliteThreadStore(db_path)

        reloaded_a = store.load("u1", "thread-a")
        reloaded_b = store.load("u1", "thread-b")
        other_user_a = store.load("u2", "thread-a")

        print("After restart  -> RAM u1/thread-a:", len(ram.load("u1", "thread-a")),
              "(lost) | SQLite u1/thread-a:", len(reloaded_a), "(restored)")
        print("Isolation      -> u1/thread-b:", [m.content for m in reloaded_b],
              "| u2/thread-a:", other_user_a)

        assert len(ram.load("u1", "thread-a")) == 0
        assert all("Go" not in m.content for m in reloaded_a)
        assert other_user_a == []

        # Compare plain sliding window vs message trimming + atomic tool pairing (limit=4).
        plain_view = before_model_window(reloaded_a, limit=4, trim_noise=False)
        trimmed_view = before_model_window(reloaded_a, limit=4, trim_noise=True)

        print("\nPlain sliding window (limit=4):")
        for m in plain_view:
            print(f"  [{m.role}] {m.content}")
        print("  Retains 'Python' decision?", any("Python" in m.content for m in plain_view))

        print("\nTrimmed + sliding window (limit=4, drops low-signal acks, keeps tool pair atomic):")
        for m in trimmed_view:
            print(f"  [{m.role}] {m.content}")
        print("  Retains 'Python' decision?", any("Python" in m.content for m in trimmed_view))

        assert not any("Python" in m.content for m in plain_view)
        assert any("Python" in m.content for m in trimmed_view)
        store.close()
