"""Two commits model the gap between a remote effect and local checkpoint."""

import sqlite3
from pathlib import Path
from tempfile import TemporaryDirectory


def execute(path, crash=False):
    db = sqlite3.connect(path)
    try:
        db.execute("CREATE TABLE IF NOT EXISTS done(step TEXT PRIMARY KEY)")
        db.execute("CREATE TABLE IF NOT EXISTS ledger(op TEXT PRIMARY KEY, amount INTEGER)")
        for step in ["reserve", "pay", "confirm"]:
            if db.execute("SELECT 1 FROM done WHERE step=?", (step,)).fetchone():
                print("Already completed:", step)
                continue
            if step == "pay":
                db.execute("INSERT OR IGNORE INTO ledger VALUES (?,?)", ("order7/pay", 80))
                db.commit()
                if crash:
                    raise InterruptedError("Stopped after the charge")
            db.execute("INSERT INTO done VALUES (?)", (step,))
            db.commit()
            print("Completed:", step)
        print("Ledger:", db.execute("SELECT * FROM ledger").fetchall())
    finally:
        db.close()


if __name__ == "__main__":
    with TemporaryDirectory() as folder:
        path = Path(folder) / "order.db"
        try:
            execute(path, crash=True)
        except InterruptedError as error:
            print(error)
        execute(path)
