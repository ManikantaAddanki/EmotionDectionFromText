"""SQLite database layer for user authentication and emotion prediction history."""

from __future__ import annotations

import json
import re
import sqlite3
from pathlib import Path
from typing import Any, Dict, List, Optional

from werkzeug.security import check_password_hash, generate_password_hash

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DB_PATH = PROJECT_ROOT / "data" / "app.db"

_EMAIL_REGEX = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")
_USERNAME_REGEX = re.compile(r"^[A-Za-z0-9_.-]{3,32}$")


def get_connection(db_path: Path = DEFAULT_DB_PATH) -> sqlite3.Connection:
    """Open a SQLite connection with row dictionary access and foreign keys enabled."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    return conn


def init_db(db_path: Path = DEFAULT_DB_PATH) -> None:
    """Initialize required SQLite tables if they do not already exist."""
    with get_connection(db_path) as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                username TEXT NOT NULL UNIQUE COLLATE NOCASE,
                email TEXT NOT NULL UNIQUE COLLATE NOCASE,
                password_hash TEXT NOT NULL,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            );

            CREATE TABLE IF NOT EXISTS prediction_history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL,
                input_text TEXT NOT NULL,
                processed_text TEXT NOT NULL,
                predicted_emotion TEXT NOT NULL,
                confidence REAL,
                probabilities_json TEXT,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY (user_id) REFERENCES users (id) ON DELETE CASCADE
            );
            """
        )


def validate_registration_input(
    username: str,
    email: str,
    password: str,
    confirm_password: Optional[str] = None,
) -> tuple[str, str]:
    """Validate and normalize registration fields, raising ValueError on invalid input."""
    clean_username = username.strip()
    clean_email = email.strip().lower()

    if not _USERNAME_REGEX.match(clean_username):
        raise ValueError(
            "Username must be 3-32 characters and contain only letters, numbers, '.', '-', or '_'."
        )
    if not _EMAIL_REGEX.match(clean_email):
        raise ValueError("Please enter a valid email address.")
    if len(password) < 6:
        raise ValueError("Password must be at least 6 characters long.")
    if confirm_password is not None and password != confirm_password:
        raise ValueError("Passwords do not match.")

    return clean_username, clean_email


def create_user(
    username: str,
    email: str,
    password: str,
    confirm_password: Optional[str] = None,
    db_path: Path = DEFAULT_DB_PATH,
) -> Dict[str, Any]:
    """Create a new user with a securely hashed password."""
    clean_username, clean_email = validate_registration_input(
        username, email, password, confirm_password
    )
    password_hash = generate_password_hash(password)

    try:
        with get_connection(db_path) as conn:
            cursor = conn.execute(
                """
                INSERT INTO users (username, email, password_hash)
                VALUES (?, ?, ?)
                """,
                (clean_username, clean_email, password_hash),
            )
            user_id = cursor.lastrowid
            row = conn.execute(
                "SELECT id, username, email, created_at FROM users WHERE id = ?",
                (user_id,),
            ).fetchone()
    except sqlite3.IntegrityError as exc:
        msg = str(exc).lower()
        if "username" in msg:
            raise ValueError("That username is already taken.") from exc
        if "email" in msg:
            raise ValueError("An account with that email already exists.") from exc
        raise ValueError("Unable to register user due to a duplicate account.") from exc

    return dict(row)


def authenticate_user(
    identifier: str,
    password: str,
    db_path: Path = DEFAULT_DB_PATH,
) -> Optional[Dict[str, Any]]:
    """Verify user credentials by username or email and return user info if valid."""
    clean_identifier = identifier.strip()
    if not clean_identifier or not password:
        return None

    with get_connection(db_path) as conn:
        row = conn.execute(
            """
            SELECT id, username, email, password_hash, created_at
            FROM users
            WHERE username = ? OR email = ?
            """,
            (clean_identifier, clean_identifier.lower()),
        ).fetchone()

    if row is None or not check_password_hash(row["password_hash"], password):
        return None

    return {
        "id": row["id"],
        "username": row["username"],
        "email": row["email"],
        "created_at": row["created_at"],
    }


def get_user_by_id(user_id: int, db_path: Path = DEFAULT_DB_PATH) -> Optional[Dict[str, Any]]:
    """Retrieve a user record by primary key."""
    with get_connection(db_path) as conn:
        row = conn.execute(
            "SELECT id, username, email, created_at FROM users WHERE id = ?",
            (user_id,),
        ).fetchone()
    return dict(row) if row is not None else None


def save_prediction(
    user_id: int,
    result: Dict[str, Any],
    db_path: Path = DEFAULT_DB_PATH,
) -> int:
    """Persist an emotion prediction result for the given user."""
    probs_json = (
        json.dumps(result["probabilities"])
        if result.get("probabilities") is not None
        else None
    )
    with get_connection(db_path) as conn:
        cursor = conn.execute(
            """
            INSERT INTO prediction_history (
                user_id, input_text, processed_text, predicted_emotion, confidence, probabilities_json
            )
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (
                user_id,
                result["text"],
                result["processed_text"],
                result["emotion"],
                result.get("confidence"),
                probs_json,
            ),
        )
        return int(cursor.lastrowid)


def get_user_predictions(
    user_id: int,
    limit: int = 10,
    db_path: Path = DEFAULT_DB_PATH,
) -> List[Dict[str, Any]]:
    """Fetch recent emotion predictions for a user."""
    with get_connection(db_path) as conn:
        rows = conn.execute(
            """
            SELECT id, input_text, processed_text, predicted_emotion, confidence, probabilities_json, created_at
            FROM prediction_history
            WHERE user_id = ?
            ORDER BY id DESC
            LIMIT ?
            """,
            (user_id, limit),
        ).fetchall()

    history = []
    for row in rows:
        item = dict(row)
        item["probabilities"] = (
            json.loads(item["probabilities_json"])
            if item["probabilities_json"]
            else None
        )
        history.append(item)
    return history


def clear_user_predictions(user_id: int, db_path: Path = DEFAULT_DB_PATH) -> None:
    """Delete all saved prediction history rows for a user."""
    with get_connection(db_path) as conn:
        conn.execute("DELETE FROM prediction_history WHERE user_id = ?", (user_id,))
