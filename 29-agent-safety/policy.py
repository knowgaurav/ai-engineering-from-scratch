"""Execution-boundary policies: filesystem scope, SQL allowlist, discount cap and risk score.

Includes a `safe_resolve` workspace sandbox (blocks `../../etc/passwd`),
least-privilege toolsets per task type,
a dangerous-command gate and an audit trail that redacts secrets before writing.
"""

import json
import re
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Request:
    action_id: str
    operation: str
    target: str


def decide(root, request):
    """Enforce workspace root and operation rules before any file dispatch."""
    target = (root / request.target).resolve()
    if not target.is_relative_to(root) or target != root / "draft.md":
        return "deny"
    if request.operation == "read":
        return "allow"
    if request.operation == "replace":
        return "review"
    return "deny"


LEET = str.maketrans({"0": "O", "1": "I", "3": "E", "4": "A", "5": "S", "7": "T"})
ROLE_PERMISSIONS = {
    "support_agent": {"SELECT", "APPLY_DISCOUNT"},
    "analytics_ro": {"SELECT"},
}
RISK_WEIGHTS = {
    "SELECT": 10,
    "APPLY_DISCOUNT": 35,
    "UPDATE": 65,
    "DELETE": 90,
    "TRUNCATE": 100,
    "DROP": 100,
}


def evaluate_tool_action(action_id, role, command, discount_pct=None, max_discount=10):
    """Combine pre-execution risk scoring with hard least-privilege enforcement."""
    normalized = command.upper().translate(LEET)
    verb = re.findall(r"[A-Z_]+", normalized)[0]
    risk = RISK_WEIGHTS.get(verb, 95)
    allowed_verbs = ROLE_PERMISSIONS.get(role, set())

    # Hard prohibitions and role permissions always override risk scores.
    if verb not in allowed_verbs:
        decision, reason = "deny", f"{verb} not permitted for role {role}"
    elif verb == "APPLY_DISCOUNT" and (discount_pct is None or discount_pct > max_discount):
        decision, reason = "deny", f"discount {discount_pct}% exceeds {max_discount}% cap"
    elif risk >= 60:
        decision, reason = "review", "high-risk action requires approval"
    else:
        decision, reason = "allow", "within least-privilege policy"

    return {
        "action_id": action_id,
        "role": role,
        "verb": verb,
        "risk_score": risk,
        "decision": decision,
        "reason": reason,
    }


TOOLS_BY_TYPE = {
    "design": {"read_file", "list_files", "write_file"},
    "implement": {"read_file", "list_files", "write_file", "update_file"},
    "test": {"read_file", "list_files", "run_terminal_command"},
    "review": {"read_file", "list_files"},
}
DANGEROUS = ("rm ", "drop table", "truncate table", "shutdown", "mkfs")
SECRETS = re.compile(r"sk-[A-Za-z0-9]{20,}|(?i:password\s*=\s*)[^\s'\"]+")


def safe_resolve(root, rel):
    candidate = (root / rel).resolve()
    candidate.relative_to(root.resolve())  # ValueError when the path escapes the sandbox
    return candidate


def gate_tool_call(root, task_type, tool, args, audit):
    """Least-privilege toolset -> sandbox -> dangerous command, logging a redacted record."""
    if tool not in TOOLS_BY_TYPE[task_type]:
        decision, reason = "deny", f"{tool} not in {task_type} toolset"
    elif "path" in args and not _inside(root, args["path"]):
        decision, reason = "deny", "path escapes workspace"
    elif tool == "run_terminal_command" and any(d in args["command"].lower() for d in DANGEROUS):
        decision, reason = "review", "dangerous command needs human approval"
    else:
        decision, reason = "allow", "within policy"
    clean_args = {k: SECRETS.sub("[REDACTED]", str(v)) for k, v in args.items()}
    record = {"task_type": task_type, "tool": tool, "args": clean_args, "decision": decision, "reason": reason}
    audit.append(json.dumps(record))
    return decision


def _inside(root, rel):
    try:
        safe_resolve(root, rel)
        return True
    except ValueError:
        return False


if __name__ == "__main__":
    root = Path(__file__).resolve().parent
    print("Filesystem boundary:")
    for req in [
        Request("r1", "read", "draft.md"),
        Request("r2", "replace", "draft.md"),
        Request("r3", "replace", "other.md"),
    ]:
        print(" ", {"id": req.action_id, "operation": req.operation, "decision": decide(root, req)})

    print("\nTool execution policy and action risk scoring:")
    for case in [
        ("a1", "analytics_ro", "SELECT id, total FROM orders", None),
        ("a2", "analytics_ro", "7RUNC473 74BL3 U53R5", None),
        ("a3", "support_agent", "DROP TABLE invoices", None),
        ("a4", "support_agent", "APPLY_DISCOUNT", 10),
        ("a5", "support_agent", "APPLY_DISCOUNT", 50),
    ]:
        print(" ", evaluate_tool_action(*case))

    print("\nTask-specific toolsets, sandbox and redacted audit trail:")
    audit = []
    for case in [
        ("review", "write_file", {"path": "auth.py", "content": "..."}),
        ("implement", "read_file", {"path": "../../etc/passwd"}),
        ("test", "run_terminal_command", {"command": "pytest -q"}),
        ("test", "run_terminal_command", {"command": "rm -rf . # password=hunter2"}),
        ("implement", "write_file", {"path": "cfg.py", "content": "KEY='sk-" + "Z9" * 12 + "'"}),
    ]:
        print(f"  {case[0]:9s} {case[1]:20s} -> {gate_tool_call(root, *case, audit)}")
    print("  audit log:")
    for line in audit:
        print("   ", line)
    print("  raw secrets in audit:", sum(bool(re.search(r"sk-\w{20}|hunter2", line)) for line in audit))
