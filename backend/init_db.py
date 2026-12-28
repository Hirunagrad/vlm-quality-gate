"""Creates the table evaluations if it does not exist yet (schema.sql). Existing rows are kept."""
import os
from db_connector import connect, where

with open(os.path.join(os.path.dirname(__file__), "schema.sql"), encoding="utf-8") as f:
    sql = f.read()
conn = connect()
with conn, conn.cursor() as cur:
    cur.execute(sql)
conn.close()
print(f"Schema ready in the {where()}.")
