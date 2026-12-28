import os
import psycopg2
from datetime import datetime

# The metric store is the database vlm_metrics, managed by the PostgreSQL DBMS.
# In CI the connection string comes from the GitHub Secret DATABASE_URL (a permanent PostgreSQL
# server, so the history of all runs is kept). Without it, the local settings below are used:
# the docker-compose container on a laptop, or the temporary service container of the CI job.
DB_PARAMS = {
    "dbname": os.environ.get("DB_NAME", "vlm_metrics"),
    "user": os.environ.get("DB_USER", "root"),
    "password": os.environ.get("DB_PASSWORD", "1234"),
    "host": os.environ.get("DB_HOST", "localhost"),
    "port": os.environ.get("DB_PORT", "5433"),
}


def connect():
    url = os.environ.get("DATABASE_URL", "").strip()
    return psycopg2.connect(url) if url else psycopg2.connect(**DB_PARAMS)


def where():
    return "permanent database (DATABASE_URL)" if os.environ.get("DATABASE_URL", "").strip() else "local database"


def log_run(model_version, scenario, deployment_status, mmd_p_value=None, similarity_score=None,
            word_overlap_error=None, chair_i=None, chair_s=None):
    """Write one row per gate run to the table evaluations (see schema.sql).
    With GATE_REQUIRE_DB=1 (set in CI) a database error is a real error and stops the job;
    on a laptop without a database it is only reported."""
    run_number = os.environ.get("GITHUB_RUN_NUMBER")
    commit_sha = (os.environ.get("GITHUB_SHA") or "")[:7] or None
    try:
        conn = connect()
        cur = conn.cursor()
        query = """
        INSERT INTO evaluations (model_version, scenario, mmd_p_value, similarity_score, word_overlap_error,
                                 chair_i, chair_s, deployment_status, run_number, commit_sha, created_at)
        VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s) RETURNING id;
        """
        values = (model_version, scenario, mmd_p_value, similarity_score, word_overlap_error,
                  chair_i, chair_s, deployment_status, int(run_number) if run_number else None,
                  commit_sha, datetime.now())
        cur.execute(query, values)
        row_id = cur.fetchone()[0]
        conn.commit()
        print(f"✅ SUCCESS: Logged run of {model_version} to the {where()} (row {row_id}, status {deployment_status})")
        cur.close()
        conn.close()
        return row_id
    except Exception as e:
        print(f"❌ DATABASE ERROR: {e}")
        if os.environ.get("GATE_REQUIRE_DB") == "1":
            raise
        return None
