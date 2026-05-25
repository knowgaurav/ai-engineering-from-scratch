"""Task workflow coordinating authentication, billing quotas, and audit logs."""

from audit import AuditEventType, AuditLog
from auth import AuthError, AuthService
from billing import BillingError, BillingService


class TaskService:
    """Creates and closes workspace tasks after auth and quota checks."""

    def __init__(self, auth: AuthService, billing: BillingService, audit: AuditLog):
        self.auth = auth
        self.billing = billing
        self.audit = audit
        self.tasks: dict[str, dict] = {}

    def create_task(self, token: str, title: str, active_seats: int) -> dict:
        """Verify session and seat quota before creating a task record."""
        try:
            user = self.auth.get_current_user(token)
        except AuthError as err:
            self.audit.record("anonymous", AuditEventType.PERMISSION_DENIED, str(err))
            raise

        if not self.billing.is_within_quota(active_seats):
            self.audit.record(user["id"], AuditEventType.QUOTA_EXCEEDED, f"seats={active_seats}")
            raise BillingError(f"Active seats {active_seats} exceed plan quota")

        task_id = f"t-{len(self.tasks) + 1}"
        task = {"id": task_id, "owner": user["id"], "title": title, "status": "open"}
        self.tasks[task_id] = task
        return task

    def close_task(self, token: str, task_id: str) -> dict:
        """Mark an existing task closed for an authenticated user."""
        user = self.auth.get_current_user(token)
        task = self.tasks[task_id]
        task["status"] = "closed"
        task["closed_by"] = user["id"]
        return task
