"""
db.py — Persistent SQLite chat session store for the YouTube RAG assistant.

Provides per-thread SQLite connections and CRUD helpers for chat messages.
The DB is auto-created at DATA_DIR/chat_sessions.db on import.
"""

from __future__ import annotations

import json
import sqlite3
import threading
from pathlib import Path

from app.config import DATA_DIR

# ---------------------------------------------------------------------------
# Connection management (thread-local so each thread gets its own connection)
# ---------------------------------------------------------------------------

_local = threading.local()
_DB_PATH: Path = DATA_DIR / "chat_sessions.db"


def _get_conn() -> sqlite3.Connection:
    """Return (or create) a per-thread SQLite connection."""
    if not hasattr(_local, "conn") or _local.conn is None:
        # Ensure the directory exists
        _DB_PATH.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(_DB_PATH), check_same_thread=False)
        conn.row_factory = sqlite3.Row
        # Enable WAL mode for better concurrent read performance
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA foreign_keys=ON;")
        _local.conn = conn
    return _local.conn


# ---------------------------------------------------------------------------
# Schema
# ---------------------------------------------------------------------------

_CREATE_TABLE_SQL = """
CREATE TABLE IF NOT EXISTS messages (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id  TEXT NOT NULL,
    role        TEXT NOT NULL,
    content     TEXT NOT NULL,
    sources     TEXT,
    created_at  TEXT DEFAULT (datetime('now'))
);
"""

_CREATE_INDEX_SQL = """
CREATE INDEX IF NOT EXISTS idx_messages_session_id
    ON messages (session_id);
"""


def init_db() -> None:
    """Create the messages table (and index) if they don't already exist."""
    conn = _get_conn()
    conn.execute(_CREATE_TABLE_SQL)
    conn.execute(_CREATE_INDEX_SQL)
    conn.commit()


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def save_message(
    session_id: str,
    role: str,
    content: str,
    sources: list | None = None,
) -> None:
    """Persist a single chat message to the DB.

    Args:
        session_id: Unique identifier for the chat session.
        role: "user" or "assistant".
        content: The text of the message.
        sources: Optional list of source dicts to serialise as JSON.
    """
    sources_json: str | None = json.dumps(sources) if sources is not None else None
    conn = _get_conn()
    conn.execute(
        "INSERT INTO messages (session_id, role, content, sources) VALUES (?, ?, ?, ?)",
        (session_id, role, content, sources_json),
    )
    conn.commit()


def load_messages(session_id: str) -> list[dict]:
    """Return all messages for *session_id* ordered by insertion order (id ASC).

    Returns:
        List of dicts with keys ``role``, ``content``, and ``sources``
        (sources is a list or None, never a raw JSON string).
    """
    conn = _get_conn()
    rows = conn.execute(
        "SELECT role, content, sources FROM messages WHERE session_id = ? ORDER BY id ASC",
        (session_id,),
    ).fetchall()

    result: list[dict] = []
    for row in rows:
        sources_val = row["sources"]
        result.append(
            {
                "role": row["role"],
                "content": row["content"],
                "sources": json.loads(sources_val) if sources_val is not None else None,
            }
        )
    return result


def list_sessions() -> list[str]:
    """Return distinct session IDs ordered by the most recent message first."""
    conn = _get_conn()
    rows = conn.execute(
        """
        SELECT session_id
        FROM messages
        GROUP BY session_id
        ORDER BY MAX(id) DESC
        """
    ).fetchall()
    return [row["session_id"] for row in rows]


def delete_session(session_id: str) -> None:
    """Delete all messages belonging to *session_id*."""
    conn = _get_conn()
    conn.execute("DELETE FROM messages WHERE session_id = ?", (session_id,))
    conn.commit()


def clear_all_sessions() -> None:
    """Wipe every message from the DB (irreversible)."""
    conn = _get_conn()
    conn.execute("DELETE FROM messages")
    conn.commit()


# ---------------------------------------------------------------------------
# Auto-initialise on import
# ---------------------------------------------------------------------------

init_db()
