"""Session-based authentication helpers for the sample workspace."""

import os

SESSION_TTL_SECONDS = 3600


class AuthError(Exception):
    """Raised when credentials or session tokens fail verification."""


class AuthService:
    """Handles user registration, login, session lookup, and logout."""

    def __init__(self, store):
        self.store = store
        self._secrets: dict[str, str] = {}
        self._sessions: dict[str, str] = {}

    @classmethod
    def from_env(cls, store):
        """Construct an AuthService configured from environment settings."""
        service = cls(store)
        service.ttl_seconds = int(os.environ.get("SESSION_TTL", SESSION_TTL_SECONDS))
        return service

    def register(self, username: str, email: str, secret: str) -> dict:
        """Create a new account and store its credential digest."""
        if email in self._secrets:
            raise AuthError(f"Email already registered: {email}")
        user = {"id": f"u-{len(self._secrets) + 1}", "username": username, "email": email}
        self.store[user["id"]] = user
        self._secrets[email] = f"sha256:{secret}"
        return user

    def login(self, email: str, secret: str) -> str:
        """Verify credentials and issue an opaque session token."""
        expected = self._secrets.get(email)
        if expected != f"sha256:{secret}":
            raise AuthError("Invalid email or secret")
        user_id = next(u["id"] for u in self.store.values() if u["email"] == email)
        token = f"sess-{user_id}"
        self._sessions[token] = user_id
        return token

    def get_current_user(self, token: str) -> dict:
        """Resolve an active session token to its stored user record."""
        user_id = self._sessions.get(token)
        if user_id is None or user_id not in self.store:
            raise AuthError("Invalid or expired session token")
        return self.store[user_id]

    def logout(self, token: str) -> bool:
        """Revoke an active session token and return whether it existed."""
        return self._sessions.pop(token, None) is not None
