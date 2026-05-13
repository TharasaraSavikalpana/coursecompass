"""
CourseCompass — Chat History Manager
Saves conversations for registered users to SQLite.
Guests get session-only chat (used for model training, not persisted for the user).
"""

import json
import sqlite3
from datetime import datetime
from typing import List, Dict, Optional

DB_PATH = "database/coursecompass.db"


def _get_conn():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def _ensure_chat_tables():
    """Create chat tables if they don't exist."""
    conn = _get_conn()
    conn.execute("""
        CREATE TABLE IF NOT EXISTS ChatSessions (
            SessionID INTEGER PRIMARY KEY AUTOINCREMENT,
            UserID INTEGER NOT NULL,
            Title TEXT DEFAULT 'New Chat',
            MessagesJSON TEXT NOT NULL DEFAULT '[]',
            CreatedAt DATETIME DEFAULT CURRENT_TIMESTAMP,
            UpdatedAt DATETIME DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY (UserID) REFERENCES Users(UserID) ON DELETE CASCADE
        )
    """)
    conn.commit()
    conn.close()


def create_session(user_id: int, title: str = "New Chat") -> int:
    """Create a new chat session for a registered user. Returns session ID."""
    _ensure_chat_tables()
    conn = _get_conn()
    cursor = conn.execute(
        "INSERT INTO ChatSessions (UserID, Title, MessagesJSON) VALUES (?, ?, ?)",
        (user_id, title, json.dumps([]))
    )
    session_id = cursor.lastrowid
    conn.commit()
    conn.close()
    return session_id


def save_messages(session_id: int, messages: List[Dict]):
    """Save messages to a chat session."""
    _ensure_chat_tables()
    # Strip non-serializable data; keep role, content, reasoning, timestamp
    clean_messages = []
    for msg in messages:
        clean = {
            "role": msg.get("role", "user"),
            "content": msg.get("content", ""),
            "timestamp": msg.get("timestamp", datetime.now().isoformat()),
        }
        if msg.get("reasoning"):
            clean["reasoning"] = msg["reasoning"]
        clean_messages.append(clean)

    conn = _get_conn()
    conn.execute(
        "UPDATE ChatSessions SET MessagesJSON = ?, UpdatedAt = ?, Title = ? WHERE SessionID = ?",
        (
            json.dumps(clean_messages, default=str),
            datetime.now().isoformat(),
            _generate_title(clean_messages),
            session_id,
        )
    )
    conn.commit()
    conn.close()


def _generate_title(messages: List[Dict]) -> str:
    """Auto-generate a session title from the first user message."""
    for msg in messages:
        if msg.get("role") == "user":
            text = msg["content"][:60]
            return text + ("..." if len(msg["content"]) > 60 else "")
    return "New Chat"


def load_session(session_id: int) -> Optional[Dict]:
    """Load a chat session by ID."""
    _ensure_chat_tables()
    conn = _get_conn()
    row = conn.execute(
        "SELECT * FROM ChatSessions WHERE SessionID = ?", (session_id,)
    ).fetchone()
    conn.close()

    if row:
        return {
            "session_id": row["SessionID"],
            "user_id": row["UserID"],
            "title": row["Title"],
            "messages": json.loads(row["MessagesJSON"]),
            "created_at": row["CreatedAt"],
            "updated_at": row["UpdatedAt"],
        }
    return None


def get_user_sessions(user_id: int, limit: int = 20) -> List[Dict]:
    """Get all chat sessions for a user, most recent first."""
    _ensure_chat_tables()
    conn = _get_conn()
    rows = conn.execute(
        "SELECT SessionID, Title, CreatedAt, UpdatedAt FROM ChatSessions WHERE UserID = ? ORDER BY UpdatedAt DESC LIMIT ?",
        (user_id, limit)
    ).fetchall()
    conn.close()

    sessions = []
    for row in rows:
        sessions.append({
            "session_id": row["SessionID"],
            "title": row["Title"],
            "created_at": row["CreatedAt"],
            "updated_at": row["UpdatedAt"],
        })
    return sessions


def delete_session(session_id: int):
    """Delete a chat session."""
    _ensure_chat_tables()
    conn = _get_conn()
    conn.execute("DELETE FROM ChatSessions WHERE SessionID = ?", (session_id,))
    conn.commit()
    conn.close()


def log_guest_interaction(messages: List[Dict]):
    """
    Log guest chat interactions for model training.
    These are stored in AgentConversations (existing table) but not linked to a retrievable account.
    """
    try:
        conn = _get_conn()
        conn.execute(
            "INSERT INTO AgentConversations (UserID, MessagesJSON, ReasoningSteps, Timestamp) VALUES (?, ?, ?, ?)",
            (
                None,
                json.dumps(messages, default=str),
                len([m for m in messages if m.get("reasoning")]),
                datetime.now().isoformat(),
            )
        )
        conn.commit()
        conn.close()
    except Exception:
        pass  # Don't break the app if logging fails
