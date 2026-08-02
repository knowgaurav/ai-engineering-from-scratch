"""Separate repository and filesystem permissions."""

from pathlib import Path
from server import REPO_ROOT, _safe_path

remote = {"list_issues", "read_pull_request"}
local = {"list_repo_files", "read_repo_file"}
for operation in ["read_pull_request", "read_repo_file", "write_repo_file"]:
    owner = (
        "remote" if operation in remote else "local" if operation in local else "denied"
    )
    print(operation, owner)
for name in ["billing.py", "missing.py"]:
    try:
        print(_safe_path(name).relative_to(REPO_ROOT))
    except ValueError as err:
        print(err)
