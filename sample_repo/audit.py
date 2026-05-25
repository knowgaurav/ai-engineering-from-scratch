"""Structured audit trail for security and quota events."""


class AuditEventType:
    """Canonical event codes written to the audit ledger."""

    PERMISSION_DENIED = "PERMISSION_DENIED"
    SESSION_REVOKED = "SESSION_REVOKED"
    QUOTA_EXCEEDED = "QUOTA_EXCEEDED"


class AuditLog:
    """Append-only ledger of authorization and billing decisions."""

    def __init__(self):
        self.entries: list[dict] = []

    def record(self, actor: str, event: str, detail: str) -> dict:
        """Append an event entry with actor, code, and detail message."""
        entry = {"actor": actor, "event": event, "detail": detail}
        self.entries.append(entry)
        return entry

    def find_denied(self, actor: str) -> list[dict]:
        """Return all PERMISSION_DENIED events logged for a given actor."""
        return [
            entry
            for entry in self.entries
            if entry["actor"] == actor and entry["event"] == AuditEventType.PERMISSION_DENIED
        ]
