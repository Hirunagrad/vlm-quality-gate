import os
import psycopg2
from datetime import datetime

# Connection settings can be overridden with environment variables (for example GitHub secrets).
DB_PARAMS = {
    "dbname": os.environ.get("DB_NAME", "vlm_metrics"),
    "user": os.environ.get("DB_USER", "root"),
    "password": os.environ.get("DB_PASSWORD", "1234"),
    "host": os.environ.get("DB_HOST", "localhost"),
    "port": os.environ.get("DB_PORT", "5433"),
}


def log_run(model_version, scenario, deployment_status, mmd_p_value=None, similarity_score=None,
            word_overlap_error=None, chair_i=None, chair_s=None):
    """Write one row per gate run to the table evaluations (see schema.sql).
    A database problem is reported but does not stop the gate."""
    try:
        conn = psycopg2.connect(**DB_PARAMS)
        cur = conn.cursor()
        query = """
        INSERT INTO evaluations (model_version, scenario, mmd_p_value, similarity_score, word_overlap_error,
                                 chair_i, chair_s, deployment_status, created_at)
        VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s) RETURNING id;
        """
        values = (model_version, scenario, mmd_p_value, similarity_score, word_overlap_error,
                  chair_i, chair_s, deployment_status, datetime.now())
        cur.execute(query, values)
        row_id = cur.fetchone()[0]
        conn.commit()
        print(f"✅ SUCCESS: Logged run of {model_version} to database (row {row_id}, status {deployment_status})")
        cur.close()
        conn.close()
    except Exception as e:
        print(f"❌ DATABASE ERROR: {e}")
