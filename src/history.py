"""Persist prediction summaries only. Local SQLite or opt-in PostgreSQL."""
from contextlib import contextmanager
from datetime import datetime, timezone
import os
from pathlib import Path
import sqlite3
import uuid

COLUMNS = ("id","created_at","model_name","engine_id","cycle","latest_rul","risk_band","upward_steps","prediction_count")

@contextmanager
def connection():
    url = os.environ.get("PREDICTIQ_DATABASE_URL")
    if url:
        import psycopg
        with psycopg.connect(url, connect_timeout=5) as conn:
            yield conn, "%s"
    else:
        path = Path(os.environ.get("PREDICTIQ_HISTORY_PATH", str(Path(__file__).resolve().parents[1]/"runtime"/"history.sqlite3")))
        path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(path, timeout=5)
        try:
            yield conn, "?"
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()


def initialize(conn):
    conn.execute("""CREATE TABLE IF NOT EXISTS prediction_history (
        id VARCHAR(36) PRIMARY KEY, created_at VARCHAR(40) NOT NULL,
        model_name VARCHAR(200) NOT NULL, engine_id INTEGER NOT NULL, cycle INTEGER NOT NULL,
        latest_rul DOUBLE PRECISION NOT NULL, risk_band VARCHAR(20) NOT NULL,
        upward_steps INTEGER NOT NULL, prediction_count INTEGER NOT NULL
    )""")


def save_prediction(model_name, summary):
    entry = {"id": str(uuid.uuid4()), "created_at": datetime.now(timezone.utc).isoformat(),
             "model_name": model_name, **summary}
    with connection() as (conn, marker):
        initialize(conn)
        sql = f"INSERT INTO prediction_history ({','.join(COLUMNS)}) VALUES ({','.join([marker]*len(COLUMNS))})"
        conn.execute(sql, tuple(entry[c] for c in COLUMNS))
    return entry["id"]


def recent_history(limit=50):
    limit = max(1, min(int(limit), 200))
    with connection() as (conn, marker):
        initialize(conn)
        rows = conn.execute(f"SELECT {','.join(COLUMNS)} FROM prediction_history ORDER BY created_at DESC LIMIT {marker}", (limit,)).fetchall()
    return [dict(zip(COLUMNS,row)) for row in rows]
