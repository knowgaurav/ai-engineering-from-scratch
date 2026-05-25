"""Seat quotas, billing charges, and refund eligibility rules."""

PLAN_LIMIT = 10
TRIAL_DAYS = 14


class BillingError(Exception):
    """Raised when an account exceeds plan quota or cannot be billed."""


class BillingService:
    """Checks seat limits, records charges, and reports refund windows."""

    def __init__(self, rate_per_seat: int = 25):
        self.rate_per_seat = rate_per_seat
        self.charges: list[dict] = []

    @staticmethod
    def is_within_quota(active_seats: int) -> bool:
        """Return True when active_seats does not exceed PLAN_LIMIT."""
        return 0 <= active_seats <= PLAN_LIMIT

    def charge_seat(self, account_id: str, seats: int) -> dict:
        """Record a seat charge after verifying the workspace plan cap."""
        if not self.is_within_quota(seats):
            raise BillingError(f"Seat count {seats} exceeds PLAN_LIMIT ({PLAN_LIMIT})")
        entry = {"account_id": account_id, "seats": seats, "amount_usd": seats * self.rate_per_seat}
        self.charges.append(entry)
        return entry

    def refund_window_days(self, tier: str) -> int:
        """Return the refund window in days for starter or enterprise plans."""
        if tier == "enterprise":
            return 30
        return TRIAL_DAYS
