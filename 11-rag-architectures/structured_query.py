"""Route exact aggregation to read-only SQL."""

import sqlite3

db = sqlite3.connect(":memory:")
db.execute("create table charges(plan text, amount integer)")
db.executemany(
    "insert into charges values(?,?)",
    [("starter", 25), ("starter", 50), ("enterprise", 200)],
)
db.execute("pragma query_only=ON")


def answer(intent, plan):
    if intent != "total":
        return "Route policy questions to text retrieval"
    total = db.execute(
        "select sum(amount) from charges where plan=?", (plan,)
    ).fetchone()[0]
    return f"USD {total}" if total is not None else "No matching rows"


for args in [("total", "starter"), ("total", "trial"), ("refund", "starter")]:
    print(args, answer(*args))
db.close()
