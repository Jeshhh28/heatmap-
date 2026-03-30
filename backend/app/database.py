"""
Lightweight SQLite-backed store.
Swap for MongoDB / PostgreSQL by replacing the methods below.
"""
import json
import sqlite3
from pathlib import Path
from datetime import datetime

DB_PATH = Path(__file__).parent.parent / "visionai.db"


class Database:
    def __init__(self):
        self._init_db()

    def _connect(self):
        conn = sqlite3.connect(str(DB_PATH))
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self):
        with self._connect() as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS sessions (
                    id          TEXT PRIMARY KEY,
                    data        TEXT NOT NULL,
                    created_at  TEXT NOT NULL
                )
            """)
            conn.commit()

    # ── Write ──────────────────────────────────────────────────────────────
    def save_session(self, session_id: str, data: dict):
        now = datetime.utcnow().isoformat()
        with self._connect() as conn:
            conn.execute(
                "INSERT OR REPLACE INTO sessions (id, data, created_at) VALUES (?,?,?)",
                (session_id, json.dumps(data, default=str), now)
            )
            conn.commit()

    # ── Read ───────────────────────────────────────────────────────────────
    def get_session(self, session_id: str) -> dict | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT data FROM sessions WHERE id=?", (session_id,)
            ).fetchone()
        if row:
            d = json.loads(row["data"])
            d["session_id"] = session_id
            return d
        return None

    def get_sessions(self, limit: int = 20, skip: int = 0) -> list:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT id, data, created_at FROM sessions ORDER BY created_at DESC LIMIT ? OFFSET ?",
                (limit, skip)
            ).fetchall()
        result = []
        for row in rows:
            d = json.loads(row["data"])
            d["session_id"]  = row["id"]
            d["created_at"]  = row["created_at"]
            # Trim heavy fields for list view
            d.pop("detections", None)
            d.pop("timeline",   None)
            result.append(d)
        return result

    def count_sessions(self) -> int:
        with self._connect() as conn:
            return conn.execute("SELECT COUNT(*) FROM sessions").fetchone()[0]

    # ── Delete ─────────────────────────────────────────────────────────────
    def delete_session(self, session_id: str):
        with self._connect() as conn:
            conn.execute("DELETE FROM sessions WHERE id=?", (session_id,))
            conn.commit()
