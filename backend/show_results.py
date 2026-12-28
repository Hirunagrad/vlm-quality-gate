"""Prints the newest rows of the metric store, so every run shows its stored result in the log."""
from db_connector import connect, where

conn = connect()
with conn, conn.cursor() as cur:
    cur.execute("""SELECT id, run_number, commit_sha, scenario, mmd_p_value, chair_s, deployment_status,
                          created_at FROM evaluations ORDER BY id DESC LIMIT 10""")
    rows = cur.fetchall()
conn.close()
head = ["id", "run", "commit", "scenario", "p_value", "chair_s", "status", "created_at"]
print(f"Newest rows in the {where()}:")
print(" | ".join(f"{h:<10}" for h in head))
for r in rows:
    print(" | ".join(f"{'' if v is None else str(v)[:19]:<10}" for v in r))
