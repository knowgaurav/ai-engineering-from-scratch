"""Build an answer from cited policy evidence."""

import ast
from retrieve import REPO


def constants(source):
    # Restrict extraction to integer assignments in the retrieved text.
    for node in ast.parse(source).body:
        if (
            isinstance(node, ast.Assign)
            and isinstance(node.value, ast.Constant)
            and type(node.value.value) == int
        ):
            for target in node.targets:
                if isinstance(target, ast.Name):
                    yield target.id, node.value.value, node.lineno


def answer(symbol, documents):
    facts = [
        (value, f"{file.name}:{line}")
        for file in documents
        for name, value, line in constants(file.read_text())
        if name == symbol
    ]
    if len({value for value, _ in facts}) != 1:
        return "Missing or conflicting evidence"
    value, ref = facts[0]
    return f"{symbol} = {value} [{ref}]"


for name in ["PLAN_LIMIT", "TRIAL_DAYS", "REFUND_FEE"]:
    for scope in [["auth.py"], ["auth.py", "billing.py"]]:
        print(scope, name, answer(name, [REPO / f for f in scope]))
