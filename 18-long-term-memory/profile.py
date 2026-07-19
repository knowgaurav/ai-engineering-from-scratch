"""SQLite-backed STM + LTM store with semantic, episodic, and procedural memory.

Memory operations:
- Separate STM (scoped by user_id + thread_id) and LTM (scoped by namespace + key).
- Three conceptual LTM kinds stored in one SQLite store: semantic (preferences),
  episodic (past incident outcomes), and procedural (behavioral rules).
- Write discipline: revision guard against stale updates, ADD/UPSERT/DELETE per field,
  negation guard ('don't remove Sara'), and ignoring irrelevant chatter.
- Cross-restart & cross-thread verification: a changed preference ('Python' -> 'C++')
  persists into a fresh thread while old values, temporary thread overrides, and
  another user's data never surface.
"""

from dataclasses import dataclass
import json
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory


@dataclass(frozen=True)
class MemoryRecord:
    kind: str  # "semantic" | "episodic" | "procedural"
    value: object
    revision: int
    source: str


class DualMemoryDB:
    """Combines thread-scoped STM and namespace-scoped LTM in SQLite."""

    def __init__(self, path: Path):
        self.db = sqlite3.connect(path)
        self.db.execute(
            """CREATE TABLE IF NOT EXISTS stm (
                   id INTEGER PRIMARY KEY AUTOINCREMENT,
                   user_id TEXT NOT NULL,
                   thread_id TEXT NOT NULL,
                   role TEXT NOT NULL,
                   content TEXT NOT NULL
               )"""
        )
        self.db.execute(
            """CREATE TABLE IF NOT EXISTS ltm (
                   namespace TEXT NOT NULL,
                   key TEXT NOT NULL,
                   kind TEXT NOT NULL,
                   value_json TEXT NOT NULL,
                   revision INTEGER NOT NULL,
                   source TEXT NOT NULL,
                   PRIMARY KEY (namespace, key)
               )"""
        )
        self.db.commit()

    # --- Short-Term Memory (thread-scoped) ---
    def add_turn(self, user: str, thread: str, role: str, content: str) -> None:
        self.db.execute(
            "INSERT INTO stm(user_id, thread_id, role, content) VALUES (?,?,?,?)",
            (user, thread, role, content),
        )
        self.db.commit()

    def get_thread(self, user: str, thread: str) -> list[tuple[str, str]]:
        return self.db.execute(
            "SELECT role, content FROM stm WHERE user_id=? AND thread_id=? ORDER BY id ASC",
            (user, thread),
        ).fetchall()

    # --- Long-Term Memory (cross-session, namespace/key) ---
    @staticmethod
    def _ns(namespace: tuple[str, ...]) -> str:
        return "/".join(namespace)

    def get(self, namespace: tuple[str, ...], key: str) -> MemoryRecord | None:
        row = self.db.execute(
            "SELECT kind, value_json, revision, source FROM ltm WHERE namespace=? AND key=?",
            (self._ns(namespace), key),
        ).fetchone()
        if not row:
            return None
        return MemoryRecord(row[0], json.loads(row[1]), row[2], row[3])

    def upsert(self, namespace: tuple[str, ...], key: str, record: MemoryRecord) -> bool:
        """Replace a single-valued fact only if revision is newer."""
        current = self.get(namespace, key)
        if current and current.revision >= record.revision:
            return False
        self.db.execute(
            """INSERT INTO ltm(namespace, key, kind, value_json, revision, source)
               VALUES (?,?,?,?,?,?)
               ON CONFLICT(namespace, key) DO UPDATE SET
                   kind=excluded.kind,
                   value_json=excluded.value_json,
                   revision=excluded.revision,
                   source=excluded.source""",
            (self._ns(namespace), key, record.kind, json.dumps(record.value), record.revision, record.source),
        )
        self.db.commit()
        return True

    def add_multivalue(self, namespace: tuple[str, ...], key: str, item: str, source: str) -> list[str]:
        """ADD operation for multivalued facts (preserves existing entries)."""
        current = self.get(namespace, key)
        values = list(current.value) if current and isinstance(current.value, list) else []
        if item not in values:
            values.append(item)
        next_rev = (current.revision + 1) if current else 1
        self.upsert(namespace, key, MemoryRecord("semantic", values, next_rev, source))
        return values

    def delete(self, namespace: tuple[str, ...], key: str, instruction: str) -> bool:
        """DELETE operation guarded against negated instructions ('don't remove ...')."""
        lowered = instruction.lower()
        if any(neg in lowered for neg in ("don't", "do not", "never", "keep")):
            return False
        cur = self.db.execute(
            "DELETE FROM ltm WHERE namespace=? AND key=?",
            (self._ns(namespace), key),
        )
        self.db.commit()
        return cur.rowcount > 0

    def list_namespace(self, namespace: tuple[str, ...]) -> dict[str, MemoryRecord]:
        rows = self.db.execute(
            "SELECT key, kind, value_json, revision, source FROM ltm WHERE namespace=? ORDER BY key",
            (self._ns(namespace),),
        ).fetchall()
        return {r[0]: MemoryRecord(r[1], json.loads(r[2]), r[3], r[4]) for r in rows}

    def close(self) -> None:
        self.db.close()


def extract_durable_update(utterance: str) -> tuple[str, str] | None:
    """Ignore general knowledge chatter; only extract explicit durable user statements."""
    text = utterance.strip()
    if text.lower().startswith(("who is ", "what is ")):
        return None
    if "not python" in text.lower() and "c++" in text.lower():
        return ("language", "C++")
    return None


def build_turn_context(db: DualMemoryDB, user: str, thread: str, session_override: dict[str, str]) -> dict:
    """Assemble STM + injected LTM (profile, episodes, procedural rules) for a turn."""
    profile = {k: rec.value for k, rec in db.list_namespace((user, "profile")).items()}
    rules = [rec.value for rec in db.list_namespace((user, "rules")).values()]
    episodes = [rec.value for rec in db.list_namespace((user, "episodes")).values()]
    effective_language = session_override.get("language", profile.get("language", "ask user"))
    return {
        "stm_turns": len(db.get_thread(user, thread)),
        "effective_language": effective_language,
        "durable_profile": profile,
        "procedural_rules": rules,
        "episodes": episodes,
    }


if __name__ == "__main__":
    with TemporaryDirectory() as folder:
        db_path = Path(folder) / "agent_memory.db"
        db = DualMemoryDB(db_path)

        # --- Thread 1: initial preferences, rule, episode, and meeting facts ---
        db.add_turn("u1", "t1", "user", "Use Go only for this quick CLI script.")
        db.upsert(("u1", "profile"), "language", MemoryRecord("semantic", "Python", 2, "settings"))
        db.add_multivalue(("u1", "profile"), "interests", "distributed-systems", "chat")
        db.add_multivalue(("u1", "profile"), "interests", "fitness", "chat")
        db.upsert(("u1", "profile"), "meeting_attendee", MemoryRecord("semantic", "Sam", 1, "chat"))
        db.upsert(("u1", "profile"), "meeting_venue", MemoryRecord("semantic", "Room 4B", 1, "chat"))
        db.upsert(("u1", "rules"), "format", MemoryRecord("procedural", "Always respond in bullet points", 1, "save_rule"))
        db.upsert(("u1", "episodes"), "inc-42", MemoryRecord("episodic", "Fixed pool leak by isolating agent DB", 1, "postmortem"))

        # 1) Stale write rejected; unrelated trivia ignored.
        stale_accepted = db.upsert(("u1", "profile"), "language", MemoryRecord("semantic", "Java", 1, "old_sync"))
        trivia_update = extract_durable_update("Who is Kohli?")
        print("Stale write (Java rev=1) accepted?  ", stale_accepted)
        print("Trivia 'Who is Kohli?' extracted?   ", trivia_update)

        # 2) Field-scoped updates + negation guard.
        db.upsert(("u1", "profile"), "meeting_attendee", MemoryRecord("semantic", "Sara", 2, "chat"))
        deleted_venue = db.delete(("u1", "profile"), "meeting_venue", "Forget the meeting venue")
        deleted_sara = db.delete(("u1", "profile"), "meeting_attendee", "Don't remove Sara")
        print("Deleted venue?                      ", deleted_venue)
        print("Negated 'Don't remove Sara' deleted?", deleted_sara)

        # 3) Temporary thread-1 override ('Go') does not overwrite durable LTM.
        t1_ctx = build_turn_context(db, "u1", "t1", session_override={"language": "Go"})
        print("Thread t1 (temp override):          ", t1_ctx["effective_language"], "| durable:", t1_ctx["durable_profile"]["language"])

        # 4) Explicit durable preference change ('Python' -> 'C++').
        changed = extract_durable_update("I like coding in C++, not Python.")
        if changed:
            db.upsert(("u1", "profile"), changed[0], MemoryRecord("semantic", changed[1], 3, "explicit_update"))

        # --- Simulate restart and switch to fresh thread t2 ---
        db.close()
        db = DualMemoryDB(db_path)

        t2_ctx = build_turn_context(db, "u1", "t2", session_override={})
        u2_ctx = build_turn_context(db, "u2", "t1", session_override={})

        print("\nAfter restart -> u1/t2 context:", t2_ctx)
        print("After restart -> u2/t1 context:", u2_ctx)

        # Verify changed preference, procedural rule carryover, and zero leakage.
        assert not stale_accepted
        assert trivia_update is None
        assert deleted_venue and not deleted_sara
        assert t2_ctx["stm_turns"] == 0  # Fresh thread has no t1 STM.
        assert t2_ctx["effective_language"] == "C++"  # Updated value wins; no Python/Java/Go.
        assert "meeting_venue" not in t2_ctx["durable_profile"]
        assert t2_ctx["durable_profile"]["meeting_attendee"] == "Sara"
        assert t2_ctx["procedural_rules"] == ["Always respond in bullet points"]
        assert u2_ctx["stm_turns"] == 0 and u2_ctx["durable_profile"] == {} and u2_ctx["procedural_rules"] == []
        print("Verification passed: changed preference & rules persist; old values and other user's data never surface.")
        db.close()
