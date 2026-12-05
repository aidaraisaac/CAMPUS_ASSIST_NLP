from backend.database import connect

with connect() as con:
    rows = con.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
    print([r[0] for r in rows])