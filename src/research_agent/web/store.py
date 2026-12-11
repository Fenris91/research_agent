"""SQLite storage for workspace documents and their chat history."""

import json
import sqlite3
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

_SCHEMA = """
CREATE TABLE IF NOT EXISTS documents (
    id TEXT PRIMARY KEY,
    title TEXT NOT NULL,
    html TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS messages (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    doc_id TEXT NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    turn TEXT NOT NULL,
    role TEXT NOT NULL,
    mode TEXT NOT NULL,
    body TEXT NOT NULL,
    meta TEXT NOT NULL DEFAULT '{}',
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_messages_doc ON messages(doc_id, id);
"""


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class WorkspaceStore:
    """Documents and chat messages. One short-lived connection per call."""

    def __init__(self, path: str = "./data/workspace.sqlite"):
        self.path = path
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as conn:
            conn.executescript(_SCHEMA)

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.path)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON")
        return conn

    # -- documents ---------------------------------------------------------

    def create_document(self, title: str = "Untitled document") -> Dict[str, Any]:
        doc_id = uuid.uuid4().hex[:12]
        now = _now()
        with self._connect() as conn:
            conn.execute(
                "INSERT INTO documents (id, title, html, created_at, updated_at) VALUES (?, ?, '', ?, ?)",
                (doc_id, title, now, now),
            )
        return {"id": doc_id, "title": title, "html": "", "created_at": now, "updated_at": now}

    def get_document(self, doc_id: str) -> Optional[Dict[str, Any]]:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM documents WHERE id = ?", (doc_id,)).fetchone()
        return dict(row) if row else None

    def latest_document(self) -> Dict[str, Any]:
        """The most recently edited document, created on first use."""
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM documents ORDER BY updated_at DESC, rowid DESC LIMIT 1").fetchone()
        return dict(row) if row else self.create_document()

    def save_document(self, doc_id: str, title: str, html: str) -> bool:
        with self._connect() as conn:
            cursor = conn.execute(
                "UPDATE documents SET title = ?, html = ?, updated_at = ? WHERE id = ?",
                (title.strip() or "Untitled document", html, _now(), doc_id),
            )
        return cursor.rowcount > 0

    # -- messages ----------------------------------------------------------

    def add_message(
        self,
        doc_id: str,
        turn: str,
        role: str,
        mode: str,
        body: str,
        meta: Optional[Dict[str, Any]] = None,
    ) -> None:
        with self._connect() as conn:
            conn.execute(
                "INSERT INTO messages (doc_id, turn, role, mode, body, meta, created_at) VALUES (?, ?, ?, ?, ?, ?, ?)",
                (doc_id, turn, role, mode, body, json.dumps(meta or {}), _now()),
            )

    def list_messages(self, doc_id: str, limit: int = 200) -> List[Dict[str, Any]]:
        """Messages for a document, oldest first."""
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM (SELECT * FROM messages WHERE doc_id = ? ORDER BY id DESC LIMIT ?) ORDER BY id",
                (doc_id, limit),
            ).fetchall()
        messages = []
        for row in rows:
            message = dict(row)
            message["meta"] = json.loads(message["meta"] or "{}")
            messages.append(message)
        return messages
