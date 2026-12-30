"""SQLite repository for VaakSetu analytics, corpus, streams, and benchmarks."""

from __future__ import annotations

import hashlib
import hmac
import json
import secrets
import sqlite3
import threading
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from vaaksetu.config import DB_PATH, MAX_CORPUS_EXAMPLES


class VaakSetuDB:
    """Thread-safe SQLite database manager for VaakSetu."""

    def __init__(self, db_path: Path | str = DB_PATH) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA foreign_keys=ON;")
        return conn

    def _init_schema(self) -> None:
        with self._lock, self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS users (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    full_name TEXT NOT NULL,
                    email TEXT NOT NULL UNIQUE,
                    password_hash TEXT NOT NULL,
                    salt TEXT NOT NULL,
                    preferred_language TEXT NOT NULL DEFAULT 'Telugu',
                    role TEXT NOT NULL DEFAULT 'Researcher',
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS sessions (
                    token TEXT PRIMARY KEY,
                    user_id INTEGER NOT NULL,
                    expires_at TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    FOREIGN KEY (user_id) REFERENCES users (id) ON DELETE CASCADE
                );

                CREATE TABLE IF NOT EXISTS analyzed_posts (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    user_id INTEGER,
                    external_id TEXT,
                    source TEXT NOT NULL DEFAULT 'manual',
                    input_mode TEXT NOT NULL DEFAULT 'text',
                    language TEXT NOT NULL,
                    original_text TEXT NOT NULL,
                    transliterated_text TEXT NOT NULL,
                    primary_script TEXT NOT NULL,
                    script_breakdown_json TEXT NOT NULL,
                    tokens_json TEXT NOT NULL,
                    attention_weights_json TEXT NOT NULL,
                    sentiment_label TEXT NOT NULL,
                    sentiment_confidence REAL NOT NULL,
                    sentiment_probs_json TEXT NOT NULL,
                    offensive_label TEXT NOT NULL,
                    offensive_prob REAL NOT NULL,
                    emotion_label TEXT NOT NULL,
                    emotion_confidence REAL NOT NULL,
                    emotion_probs_json TEXT NOT NULL,
                    latency_ms REAL NOT NULL,
                    created_at TEXT NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_posts_lang_time
                    ON analyzed_posts (language, created_at DESC);
                CREATE INDEX IF NOT EXISTS idx_posts_source_time
                    ON analyzed_posts (source, created_at DESC);

                CREATE TABLE IF NOT EXISTS corpus_examples (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    dataset_name TEXT NOT NULL,
                    language TEXT NOT NULL,
                    text TEXT NOT NULL,
                    transliterated_text TEXT,
                    sentiment_label TEXT NOT NULL,
                    offensive_label TEXT NOT NULL,
                    emotion_label TEXT NOT NULL,
                    split TEXT NOT NULL DEFAULT 'train',
                    is_augmented INTEGER NOT NULL DEFAULT 0,
                    augmentation_method TEXT,
                    created_at TEXT NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_corpus_dataset_lang_split
                    ON corpus_examples (dataset_name, language, split, is_augmented);

                CREATE TABLE IF NOT EXISTS experiment_runs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    run_name TEXT NOT NULL,
                    study_type TEXT NOT NULL,
                    backbone TEXT NOT NULL,
                    task_mode TEXT NOT NULL,
                    language_scope TEXT NOT NULL,
                    use_augmentation INTEGER NOT NULL DEFAULT 0,
                    alpha REAL NOT NULL DEFAULT 1.0,
                    beta REAL NOT NULL DEFAULT 0.9,
                    gamma REAL NOT NULL DEFAULT 1.1,
                    sentiment_macro_f1 REAL NOT NULL,
                    offensive_macro_f1 REAL NOT NULL,
                    emotion_macro_f1 REAL NOT NULL,
                    overall_macro_f1 REAL NOT NULL,
                    details_json TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS stream_sessions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    mode TEXT NOT NULL,
                    languages_json TEXT NOT NULL,
                    keywords_json TEXT NOT NULL,
                    tweets_processed INTEGER NOT NULL DEFAULT 0,
                    avg_latency_ms REAL NOT NULL DEFAULT 0.0,
                    status TEXT NOT NULL DEFAULT 'idle',
                    started_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );
                """
            )
            # Safe schema migrations for existing SQLite databases
            cols = {
                r["name"]
                for r in conn.execute("PRAGMA table_info(analyzed_posts)").fetchall()
            }
            if "user_id" not in cols:
                conn.execute("ALTER TABLE analyzed_posts ADD COLUMN user_id INTEGER;")
            if "input_mode" not in cols:
                conn.execute(
                    "ALTER TABLE analyzed_posts ADD COLUMN input_mode TEXT NOT NULL DEFAULT 'text';"
                )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_posts_user_time ON analyzed_posts (user_id, created_at DESC);"
            )

    @staticmethod
    def _now_iso() -> str:
        return datetime.now(timezone.utc).isoformat()

    @staticmethod
    def _hash_password(password: str, salt: str) -> str:
        dk = hashlib.pbkdf2_hmac(
            "sha256", password.encode("utf-8"), salt.encode("utf-8"), 120_000
        )
        return dk.hex()

    def register_user(
        self,
        full_name: str,
        email: str,
        password: str,
        preferred_language: str = "Telugu",
        role: str = "Researcher",
    ) -> Dict[str, Any]:
        """Register a new user account and return user + session token."""
        clean_email = email.strip().lower()
        clean_name = full_name.strip()
        if not clean_name or not clean_email or len(password) < 4:
            raise ValueError("Name, valid email, and password (min 4 chars) are required.")

        salt = secrets.token_hex(16)
        pw_hash = self._hash_password(password, salt)
        now = self._now_iso()

        with self._lock, self._connect() as conn:
            existing = conn.execute(
                "SELECT id FROM users WHERE email = ?", (clean_email,)
            ).fetchone()
            if existing is not None:
                raise ValueError("An account with this email already exists.")

            cur = conn.execute(
                """
                INSERT INTO users (full_name, email, password_hash, salt, preferred_language, role, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (clean_name, clean_email, pw_hash, salt, preferred_language, role, now),
            )
            user_id = int(cur.lastrowid)
            token = self._create_session_in_conn(conn, user_id)
            user_row = conn.execute(
                "SELECT id, full_name, email, preferred_language, role, created_at FROM users WHERE id = ?",
                (user_id,),
            ).fetchone()
        return {"user": dict(user_row), "token": token}

    def authenticate_user(self, email: str, password: str) -> Dict[str, Any]:
        """Verify credentials and issue a new session token."""
        clean_email = email.strip().lower()
        with self._lock, self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM users WHERE email = ?", (clean_email,)
            ).fetchone()
            if row is None:
                raise ValueError("Invalid email or password.")
            expected = self._hash_password(password, row["salt"])
            if not hmac.compare_digest(expected, row["password_hash"]):
                raise ValueError("Invalid email or password.")
            token = self._create_session_in_conn(conn, int(row["id"]))
            user = {
                "id": int(row["id"]),
                "full_name": row["full_name"],
                "email": row["email"],
                "preferred_language": row["preferred_language"],
                "role": row["role"],
                "created_at": row["created_at"],
            }
        return {"user": user, "token": token}

    def _create_session_in_conn(self, conn: sqlite3.Connection, user_id: int) -> str:
        token = secrets.token_urlsafe(32)
        now = datetime.now(timezone.utc)
        expires = (now + timedelta(days=7)).isoformat()
        conn.execute(
            "INSERT INTO sessions (token, user_id, expires_at, created_at) VALUES (?, ?, ?, ?)",
            (token, user_id, expires, now.isoformat()),
        )
        return token

    def get_user_by_token(self, token: Optional[str]) -> Optional[Dict[str, Any]]:
        """Resolve an active session token to a user dictionary."""
        if not token:
            return None
        with self._lock, self._connect() as conn:
            row = conn.execute(
                """
                SELECT u.id, u.full_name, u.email, u.preferred_language, u.role, u.created_at, s.expires_at
                FROM sessions s
                JOIN users u ON u.id = s.user_id
                WHERE s.token = ?
                """,
                (token,),
            ).fetchone()
            if row is None:
                return None
            if row["expires_at"] < self._now_iso():
                conn.execute("DELETE FROM sessions WHERE token = ?", (token,))
                return None
            item = dict(row)
            item.pop("expires_at", None)
            return item

    def logout_token(self, token: Optional[str]) -> None:
        if not token:
            return
        with self._lock, self._connect() as conn:
            conn.execute("DELETE FROM sessions WHERE token = ?", (token,))

    def update_user_name(self, user_id: int, new_name: str) -> Optional[Dict[str, Any]]:
        clean = new_name.strip()
        if not clean:
            return None
        with self._lock, self._connect() as conn:
            conn.execute(
                "UPDATE users SET full_name = ? WHERE id = ?", (clean, user_id)
            )
            row = conn.execute(
                "SELECT id, full_name, email, preferred_language, role, created_at FROM users WHERE id = ?",
                (user_id,),
            ).fetchone()
        return dict(row) if row else None

    def save_analyzed_post(self, record: Dict[str, Any]) -> int:
        """Persist a single analyzed post and return its row ID."""
        created_at = record.get("created_at") or self._now_iso()
        with self._lock, self._connect() as conn:
            cursor = conn.execute(
                """
                INSERT INTO analyzed_posts (
                    user_id, external_id, source, input_mode, language, original_text, transliterated_text,
                    primary_script, script_breakdown_json, tokens_json, attention_weights_json,
                    sentiment_label, sentiment_confidence, sentiment_probs_json,
                    offensive_label, offensive_prob,
                    emotion_label, emotion_confidence, emotion_probs_json,
                    latency_ms, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    record.get("user_id"),
                    record.get("external_id"),
                    record.get("source", "manual"),
                    record.get("input_mode", "text"),
                    record["language"],
                    record["original_text"],
                    record["transliterated_text"],
                    record["primary_script"],
                    json.dumps(record["script_breakdown"], ensure_ascii=False),
                    json.dumps(record["tokens"], ensure_ascii=False),
                    json.dumps(record["attention_weights"]),
                    record["sentiment_label"],
                    float(record["sentiment_confidence"]),
                    json.dumps(record["sentiment_probs"]),
                    record["offensive_label"],
                    float(record["offensive_prob"]),
                    record["emotion_label"],
                    float(record["emotion_confidence"]),
                    json.dumps(record["emotion_probs"]),
                    float(record["latency_ms"]),
                    created_at,
                ),
            )
            return int(cursor.lastrowid)

    def get_analyzed_posts(
        self,
        language: Optional[str] = None,
        source: Optional[str] = None,
        user_id: Optional[int] = None,
        search: Optional[str] = None,
        limit: int = 200,
    ) -> List[Dict[str, Any]]:
        """Retrieve recent analyzed posts filtered by language, source, user_id, and search text."""
        clauses: List[str] = []
        params: List[Any] = []
        if language and language not in ("All", "All Languages"):
            clauses.append("language = ?")
            params.append(language)
        if source and source != "All":
            clauses.append("source = ?")
            params.append(source)
        if user_id is not None:
            clauses.append("user_id = ?")
            params.append(int(user_id))
        if search and search.strip():
            clauses.append("(original_text LIKE ? OR transliterated_text LIKE ?)")
            pattern = f"%{search.strip()}%"
            params.extend([pattern, pattern])

        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        query = f"""
            SELECT * FROM analyzed_posts
            {where_sql}
            ORDER BY id DESC
            LIMIT ?
        """
        params.append(limit)
        with self._lock, self._connect() as conn:
            rows = conn.execute(query, params).fetchall()

        results: List[Dict[str, Any]] = []
        for row in rows:
            item = dict(row)
            item["script_breakdown"] = json.loads(item.pop("script_breakdown_json"))
            item["tokens"] = json.loads(item.pop("tokens_json"))
            item["attention_weights"] = json.loads(item.pop("attention_weights_json"))
            item["sentiment_probs"] = json.loads(item.pop("sentiment_probs_json"))
            item["emotion_probs"] = json.loads(item.pop("emotion_probs_json"))
            results.append(item)
        return results

    def delete_analyzed_post(self, post_id: int, user_id: Optional[int] = None) -> bool:
        """Delete a single analyzed post (scoped to user_id if provided)."""
        with self._lock, self._connect() as conn:
            if user_id is not None:
                cur = conn.execute(
                    "DELETE FROM analyzed_posts WHERE id = ? AND user_id = ?",
                    (post_id, user_id),
                )
            else:
                cur = conn.execute("DELETE FROM analyzed_posts WHERE id = ?", (post_id,))
            return cur.rowcount > 0

    def clear_user_history(self, user_id: int) -> int:
        """Delete all analyzed posts belonging to a specific user."""
        with self._lock, self._connect() as conn:
            cur = conn.execute("DELETE FROM analyzed_posts WHERE user_id = ?", (user_id,))
            return int(cur.rowcount)

    def get_post_count(self, language: Optional[str] = None) -> int:
        """Count analyzed posts."""
        with self._lock, self._connect() as conn:
            if language and language != "All":
                row = conn.execute(
                    "SELECT COUNT(*) AS cnt FROM analyzed_posts WHERE language = ?",
                    (language,),
                ).fetchone()
            else:
                row = conn.execute("SELECT COUNT(*) AS cnt FROM analyzed_posts").fetchone()
        return int(row["cnt"]) if row else 0

    def insert_corpus_examples(self, rows: List[Dict[str, Any]]) -> int:
        """Bulk-insert corpus examples enforcing the 100K example capacity limit."""
        if not rows:
            return 0
        with self._lock, self._connect() as conn:
            existing = int(
                conn.execute("SELECT COUNT(*) AS cnt FROM corpus_examples").fetchone()["cnt"]
            )
            remaining = max(0, MAX_CORPUS_EXAMPLES - existing)
            batch = rows[:remaining]
            if not batch:
                return 0
            now = self._now_iso()
            payload = [
                (
                    r["dataset_name"],
                    r["language"],
                    r["text"],
                    r.get("transliterated_text") or r["text"],
                    r["sentiment_label"],
                    r["offensive_label"],
                    r["emotion_label"],
                    "train" if int(r.get("is_augmented", 0)) else r.get("split", "train"),
                    int(bool(r.get("is_augmented", False))),
                    r.get("augmentation_method"),
                    r.get("created_at") or now,
                )
                for r in batch
            ]
            conn.executemany(
                """
                INSERT INTO corpus_examples (
                    dataset_name, language, text, transliterated_text,
                    sentiment_label, offensive_label, emotion_label,
                    split, is_augmented, augmentation_method, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                payload,
            )
            return len(payload)

    def get_corpus_examples(
        self,
        dataset_name: Optional[str] = None,
        language: Optional[str] = None,
        split: Optional[str] = None,
        include_augmented: bool = True,
        limit: int = 5000,
    ) -> List[Dict[str, Any]]:
        """Query corpus examples; augmented samples are strictly excluded from val/test splits."""
        clauses: List[str] = []
        params: List[Any] = []
        if dataset_name and dataset_name != "All":
            clauses.append("dataset_name = ?")
            params.append(dataset_name)
        if language and language != "All":
            clauses.append("language = ?")
            params.append(language)
        if split and split != "All":
            clauses.append("split = ?")
            params.append(split)
            if split in {"val", "test"}:
                clauses.append("is_augmented = 0")
        if not include_augmented:
            clauses.append("is_augmented = 0")

        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        query = f"SELECT * FROM corpus_examples {where_sql} ORDER BY id ASC LIMIT ?"
        params.append(limit)
        with self._lock, self._connect() as conn:
            rows = conn.execute(query, params).fetchall()
        return [dict(r) for r in rows]

    def get_corpus_summary(self) -> Dict[str, Any]:
        """Return aggregated counts by dataset, language, split, and augmentation flag."""
        with self._lock, self._connect() as conn:
            total = int(
                conn.execute("SELECT COUNT(*) AS cnt FROM corpus_examples").fetchone()["cnt"]
            )
            by_dataset = [
                dict(r)
                for r in conn.execute(
                    """
                    SELECT dataset_name, language, split, is_augmented, COUNT(*) AS count
                    FROM corpus_examples
                    GROUP BY dataset_name, language, split, is_augmented
                    ORDER BY dataset_name, language, split
                    """
                ).fetchall()
            ]
        return {"total_examples": total, "max_capacity": MAX_CORPUS_EXAMPLES, "breakdown": by_dataset}

    def save_experiment_run(self, run: Dict[str, Any]) -> int:
        """Persist a benchmark, ablation, or training run."""
        with self._lock, self._connect() as conn:
            cursor = conn.execute(
                """
                INSERT INTO experiment_runs (
                    run_name, study_type, backbone, task_mode, language_scope,
                    use_augmentation, alpha, beta, gamma,
                    sentiment_macro_f1, offensive_macro_f1, emotion_macro_f1,
                    overall_macro_f1, details_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    run["run_name"],
                    run["study_type"],
                    run["backbone"],
                    run["task_mode"],
                    run["language_scope"],
                    int(bool(run.get("use_augmentation", False))),
                    float(run.get("alpha", 1.0)),
                    float(run.get("beta", 0.9)),
                    float(run.get("gamma", 1.1)),
                    float(run["sentiment_macro_f1"]),
                    float(run["offensive_macro_f1"]),
                    float(run["emotion_macro_f1"]),
                    float(run["overall_macro_f1"]),
                    json.dumps(run.get("details", {}), ensure_ascii=False),
                    run.get("created_at") or self._now_iso(),
                ),
            )
            return int(cursor.lastrowid)

    def get_experiment_runs(self, study_type: Optional[str] = None) -> List[Dict[str, Any]]:
        """List saved benchmark and ablation experiment runs."""
        with self._lock, self._connect() as conn:
            if study_type and study_type != "All":
                rows = conn.execute(
                    "SELECT * FROM experiment_runs WHERE study_type = ? ORDER BY id DESC",
                    (study_type,),
                ).fetchall()
            else:
                rows = conn.execute("SELECT * FROM experiment_runs ORDER BY id DESC").fetchall()
        out: List[Dict[str, Any]] = []
        for row in rows:
            item = dict(row)
            item["use_augmentation"] = bool(item["use_augmentation"])
            item["details"] = json.loads(item.pop("details_json"))
            out.append(item)
        return out

    def clear_experiment_runs(self) -> None:
        """Remove all experiment runs (used before refreshing baseline suites)."""
        with self._lock, self._connect() as conn:
            conn.execute("DELETE FROM experiment_runs")

    def create_or_update_stream_session(
        self,
        mode: str,
        languages: List[str],
        keywords: List[str],
        status: str,
        tweets_processed: int = 0,
        avg_latency_ms: float = 0.0,
        session_id: Optional[int] = None,
    ) -> int:
        """Track active or past Twitter/X stream ingestion sessions."""
        now = self._now_iso()
        with self._lock, self._connect() as conn:
            if session_id is None:
                cursor = conn.execute(
                    """
                    INSERT INTO stream_sessions (
                        mode, languages_json, keywords_json,
                        tweets_processed, avg_latency_ms, status, started_at, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        mode,
                        json.dumps(languages),
                        json.dumps(keywords),
                        tweets_processed,
                        avg_latency_ms,
                        status,
                        now,
                        now,
                    ),
                )
                return int(cursor.lastrowid)
            conn.execute(
                """
                UPDATE stream_sessions
                SET tweets_processed = ?, avg_latency_ms = ?, status = ?, updated_at = ?
                WHERE id = ?
                """,
                (tweets_processed, avg_latency_ms, status, now, session_id),
            )
            return session_id

    def get_latest_stream_session(self) -> Optional[Dict[str, Any]]:
        """Get the most recent stream session."""
        with self._lock, self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM stream_sessions ORDER BY id DESC LIMIT 1"
            ).fetchone()
        if not row:
            return None
        item = dict(row)
        item["languages"] = json.loads(item.pop("languages_json"))
        item["keywords"] = json.loads(item.pop("keywords_json"))
        return item


_SHARED_DB: Optional[VaakSetuDB] = None
_DB_LOCK = threading.Lock()


def get_db(db_path: Path | str = DB_PATH) -> VaakSetuDB:
    """Return a shared VaakSetuDB instance for the given path."""
    global _SHARED_DB
    resolved = Path(db_path)
    with _DB_LOCK:
        if _SHARED_DB is None or _SHARED_DB.db_path != resolved:
            _SHARED_DB = VaakSetuDB(resolved)
        return _SHARED_DB
