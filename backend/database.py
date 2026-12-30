"""Database persistence for VaakSetu React + FastAPI platform.

Automatically uses:
- PostgreSQL (Supabase / Render / Neon) when DATABASE_URL is set.
- Local SQLite (backend/vaaksetu_records.db) when DATABASE_URL is not set
  (or when an explicit db_path is passed, e.g., during automated tests).
"""

from __future__ import annotations

import hashlib
import hmac
import json
import os
import secrets
import sqlite3
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

BACKEND_DIR = Path(__file__).resolve().parent
RECORDS_DB_PATH = BACKEND_DIR / "vaaksetu_records.db"


class RecordsDatabase:
    """Thread-safe dual PostgreSQL (Supabase) / SQLite manager for users & analyses."""

    def __init__(
        self,
        db_path: Path | str = RECORDS_DB_PATH,
        database_url: Optional[str] = None,
    ) -> None:
        self.db_path = Path(db_path)
        env_url = (database_url if database_url is not None else os.environ.get("DATABASE_URL", "")).strip()
        # Normalize legacy postgres:// URLs for psycopg 3
        if env_url.startswith("postgres://"):
            env_url = "postgresql://" + env_url[len("postgres://") :]
        self.database_url = env_url
        self.is_postgres = bool(self.database_url)
        self._lock = threading.RLock()
        if not self.is_postgres:
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.init_db()

    @property
    def backend_name(self) -> str:
        return "postgresql" if self.is_postgres else self.db_path.name

    def _placeholder(self) -> str:
        return "%s" if self.is_postgres else "?"

    def _connect_sqlite(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        return conn

    def _connect_pg(self):
        try:
            import psycopg
            from psycopg.rows import dict_row
        except ImportError as exc:
            raise RuntimeError(
                "PostgreSQL mode requires 'psycopg[binary]'. Run: python -m pip install 'psycopg[binary]>=3.2.0'"
            ) from exc
        return psycopg.connect(self.database_url, row_factory=dict_row, autocommit=True)

    def _connect(self):
        return self._connect_pg() if self.is_postgres else self._connect_sqlite()

    def init_db(self) -> None:
        with self._lock:
            if self.is_postgres:
                with self._connect_pg() as conn:
                    with conn.cursor() as cur:
                        cur.execute(
                            """
                            CREATE TABLE IF NOT EXISTS users (
                                id SERIAL PRIMARY KEY,
                                full_name TEXT NOT NULL,
                                email TEXT UNIQUE NOT NULL,
                                password_hash TEXT NOT NULL,
                                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                            );
                            """
                        )
                        cur.execute(
                            """
                            CREATE TABLE IF NOT EXISTS analyses (
                                id SERIAL PRIMARY KEY,
                                user_email TEXT NOT NULL,
                                source_type TEXT NOT NULL,
                                original_text TEXT NOT NULL,
                                normalized_text TEXT NOT NULL,
                                detected_language TEXT NOT NULL,
                                detected_script TEXT NOT NULL,
                                backbone TEXT NOT NULL,
                                sentiment_label TEXT NOT NULL,
                                sentiment_conf DOUBLE PRECISION NOT NULL,
                                sentiment_probs_json TEXT NOT NULL,
                                offensive_label TEXT NOT NULL,
                                offensive_prob DOUBLE PRECISION NOT NULL,
                                emotion_label TEXT NOT NULL,
                                emotion_conf DOUBLE PRECISION NOT NULL,
                                emotion_probs_json TEXT NOT NULL,
                                token_attentions_json TEXT NOT NULL,
                                linguistic_note TEXT,
                                latency_ms DOUBLE PRECISION NOT NULL,
                                created_at_ms BIGINT NOT NULL
                            );
                            """
                        )
                        cur.execute(
                            """
                            CREATE INDEX IF NOT EXISTS idx_analyses_user_time
                                ON analyses (user_email, created_at_ms DESC);
                            """
                        )
            else:
                with self._connect_sqlite() as conn:
                    conn.executescript(
                        """
                        CREATE TABLE IF NOT EXISTS users (
                            id INTEGER PRIMARY KEY AUTOINCREMENT,
                            full_name TEXT NOT NULL,
                            email TEXT UNIQUE NOT NULL,
                            password_hash TEXT NOT NULL,
                            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                        );

                        CREATE TABLE IF NOT EXISTS analyses (
                            id INTEGER PRIMARY KEY AUTOINCREMENT,
                            user_email TEXT NOT NULL,
                            source_type TEXT NOT NULL,
                            original_text TEXT NOT NULL,
                            normalized_text TEXT NOT NULL,
                            detected_language TEXT NOT NULL,
                            detected_script TEXT NOT NULL,
                            backbone TEXT NOT NULL,
                            sentiment_label TEXT NOT NULL,
                            sentiment_conf REAL NOT NULL,
                            sentiment_probs_json TEXT NOT NULL,
                            offensive_label TEXT NOT NULL,
                            offensive_prob REAL NOT NULL,
                            emotion_label TEXT NOT NULL,
                            emotion_conf REAL NOT NULL,
                            emotion_probs_json TEXT NOT NULL,
                            token_attentions_json TEXT NOT NULL,
                            linguistic_note TEXT,
                            latency_ms REAL NOT NULL,
                            created_at_ms INTEGER NOT NULL
                        );

                        CREATE INDEX IF NOT EXISTS idx_analyses_user_time
                            ON analyses (user_email, created_at_ms DESC);
                        """
                    )

    @staticmethod
    def hash_password(password: str, salt: Optional[str] = None) -> str:
        s = salt or secrets.token_hex(16)
        digest = hashlib.sha256(f"{s}:{password}".encode("utf-8")).hexdigest()
        return f"{s}:{digest}"

    @classmethod
    def verify_password(cls, password: str, stored_hash: str) -> bool:
        if ":" not in stored_hash:
            return False
        salt, expected = stored_hash.split(":", 1)
        candidate = hashlib.sha256(f"{salt}:{password}".encode("utf-8")).hexdigest()
        return hmac.compare_digest(candidate, expected)

    def register_user(self, full_name: str, email: str, password: str) -> Dict[str, Any]:
        clean_name = full_name.strip()
        clean_email = email.strip().lower()
        if not clean_name or not clean_email or len(password) < 4:
            raise ValueError("Full name, valid email, and password (min 4 chars) are required.")

        pw_hash = self.hash_password(password)
        p = self._placeholder()
        with self._lock, self._connect() as conn:
            existing = conn.execute(
                f"SELECT id FROM users WHERE email = {p}", (clean_email,)
            ).fetchone()
            if existing is not None:
                raise ValueError("An account with this email already exists.")
            conn.execute(
                f"INSERT INTO users (full_name, email, password_hash) VALUES ({p}, {p}, {p})",
                (clean_name, clean_email, pw_hash),
            )
            row = conn.execute(
                f"SELECT id, full_name, email, created_at FROM users WHERE email = {p}",
                (clean_email,),
            ).fetchone()
        return {"id": row["id"], "name": row["full_name"], "email": row["email"]}

    def authenticate_user(self, email: str, password: str) -> Dict[str, Any]:
        clean_email = email.strip().lower()
        p = self._placeholder()
        with self._lock, self._connect() as conn:
            row = conn.execute(
                f"SELECT id, full_name, email, password_hash FROM users WHERE email = {p}",
                (clean_email,),
            ).fetchone()
            if row is None or not self.verify_password(password, row["password_hash"]):
                raise ValueError("Invalid email or password.")
        return {"id": row["id"], "name": row["full_name"], "email": row["email"]}

    def update_user_name(self, email: str, new_name: str) -> Dict[str, Any]:
        clean_email = email.strip().lower()
        clean_name = new_name.strip()
        if not clean_name:
            raise ValueError("New name cannot be empty.")
        p = self._placeholder()
        with self._lock, self._connect() as conn:
            cur = conn.execute(
                f"UPDATE users SET full_name = {p} WHERE email = {p}",
                (clean_name, clean_email),
            )
            if cur.rowcount == 0:
                raise ValueError("User not found.")
            row = conn.execute(
                f"SELECT id, full_name, email FROM users WHERE email = {p}",
                (clean_email,),
            ).fetchone()
        return {"id": row["id"], "name": row["full_name"], "email": row["email"]}

    def insert_analysis(self, record: Dict[str, Any]) -> Dict[str, Any]:
        created_at_ms = int(record.get("created_at_ms") or time.time() * 1000)
        p = self._placeholder()
        placeholders = ", ".join([p] * 19)
        params = (
            record["user_email"].strip().lower(),
            record["source_type"],
            record["original_text"],
            record["normalized_text"],
            record["detected_language"],
            record["detected_script"],
            record["backbone"],
            record["sentiment_label"],
            float(record["sentiment_conf"]),
            json.dumps(record["sentiment_probs"]),
            record["offensive_label"],
            float(record["offensive_prob"]),
            record["emotion_label"],
            float(record["emotion_conf"]),
            json.dumps(record["emotion_probs"]),
            json.dumps(record["token_attentions"], ensure_ascii=False),
            record.get("linguistic_note", ""),
            float(record["latency_ms"]),
            created_at_ms,
        )
        returning = " RETURNING id" if self.is_postgres else ""
        with self._lock, self._connect() as conn:
            cur = conn.execute(
                f"""
                INSERT INTO analyses (
                    user_email, source_type, original_text, normalized_text,
                    detected_language, detected_script, backbone,
                    sentiment_label, sentiment_conf, sentiment_probs_json,
                    offensive_label, offensive_prob,
                    emotion_label, emotion_conf, emotion_probs_json,
                    token_attentions_json, linguistic_note, latency_ms, created_at_ms
                ) VALUES ({placeholders}){returning}
                """,
                params,
            )
            if self.is_postgres:
                row = cur.fetchone()
                record_id = int(row["id"])
            else:
                record_id = int(cur.lastrowid)
        return {**record, "id": record_id, "created_at_ms": created_at_ms}

    def get_analyses(self, email: str, limit: int = 300) -> List[Dict[str, Any]]:
        clean_email = email.strip().lower()
        p = self._placeholder()
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                f"""
                SELECT * FROM analyses
                WHERE user_email = {p}
                ORDER BY created_at_ms DESC, id DESC
                LIMIT {p}
                """,
                (clean_email, limit),
            ).fetchall()

        results: List[Dict[str, Any]] = []
        for r in rows:
            item = dict(r)
            item["sentiment_probs"] = json.loads(item.pop("sentiment_probs_json"))
            item["emotion_probs"] = json.loads(item.pop("emotion_probs_json"))
            item["token_attentions"] = json.loads(item.pop("token_attentions_json"))
            results.append(item)
        return results

    def delete_analysis(self, record_id: int) -> bool:
        p = self._placeholder()
        with self._lock, self._connect() as conn:
            cur = conn.execute(f"DELETE FROM analyses WHERE id = {p}", (record_id,))
            return cur.rowcount > 0

    def clear_analyses(self, email: str) -> int:
        clean_email = email.strip().lower()
        p = self._placeholder()
        with self._lock, self._connect() as conn:
            cur = conn.execute(f"DELETE FROM analyses WHERE user_email = {p}", (clean_email,))
            return int(cur.rowcount)


_DB_INSTANCE: Optional[RecordsDatabase] = None
_DB_LOCK = threading.Lock()


def get_records_db(db_path: Path | str = RECORDS_DB_PATH) -> RecordsDatabase:
    global _DB_INSTANCE
    resolved = Path(db_path)
    # Honor explicit custom SQLite paths (e.g., pytest temp DBs) even if DATABASE_URL is set
    use_env_pg = resolved == RECORDS_DB_PATH and bool(os.environ.get("DATABASE_URL", "").strip())
    with _DB_LOCK:
        if (
            _DB_INSTANCE is None
            or _DB_INSTANCE.db_path != resolved
            or _DB_INSTANCE.is_postgres != use_env_pg
        ):
            _DB_INSTANCE = RecordsDatabase(
                resolved,
                database_url=os.environ.get("DATABASE_URL", "") if use_env_pg else "",
            )
        return _DB_INSTANCE
