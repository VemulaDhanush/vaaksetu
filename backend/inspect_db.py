"""Formatted table viewer for backend/vaaksetu_records.db."""

import sqlite3
from pathlib import Path

DB_FILE = Path(__file__).resolve().parent / "vaaksetu_records.db"


def print_table(title: str, rows: list[sqlite3.Row], max_col_width: int = 32) -> None:
    print(f"\n=== {title} ({len(rows)} rows) ===")
    if not rows:
        print("(empty)")
        return

    cols = list(rows[0].keys())
    str_rows = []
    for row in rows:
        formatted = []
        for c in cols:
            val = "" if row[c] is None else str(row[c]).replace("\n", " ")
            if len(val) > max_col_width:
                val = val[: max_col_width - 3] + "..."
            formatted.append(val)
        str_rows.append(formatted)

    widths = [len(c) for c in cols]
    for r in str_rows:
        for i, cell in enumerate(r):
            widths[i] = max(widths[i], len(cell))

    sep = "+-" + "-+-".join("-" * w for w in widths) + "-+"
    header = "| " + " | ".join(c.ljust(widths[i]) for i, c in enumerate(cols)) + " |"

    print(sep)
    print(header)
    print(sep)
    for r in str_rows:
        print("| " + " | ".join(r[i].ljust(widths[i]) for i in range(len(cols))) + " |")
    print(sep)


if __name__ == "__main__":
    if not DB_FILE.exists():
        print(f"Database not created yet at {DB_FILE}. Start FastAPI or register a user first.")
        raise SystemExit(0)

    conn = sqlite3.connect(str(DB_FILE))
    conn.row_factory = sqlite3.Row

    users = conn.execute(
        "SELECT id, full_name, email, created_at FROM users ORDER BY id DESC"
    ).fetchall()
    print_table("USERS TABLE", users)

    analyses = conn.execute(
        """
        SELECT id, user_email, source_type, detected_language AS lang,
               detected_script AS script, original_text,
               sentiment_label AS sentiment, offensive_label AS offensive,
               emotion_label AS emotion, latency_ms
        FROM analyses
        ORDER BY id DESC
        LIMIT 25
        """
    ).fetchall()
    print_table("ANALYSES TABLE (Latest 25)", analyses)
