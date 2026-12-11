"""SQLite persistence and aggregation helpers for triaged support tickets."""

from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator, Optional

DB_PATH = Path(__file__).resolve().parent / "tickets.db"

CATEGORIES = ["Billing", "Bug report", "Account", "Order/Delivery", "Other"]
PRIORITIES = ["P1", "P2", "P3", "P4"]


@contextmanager
def get_connection() -> Iterator[sqlite3.Connection]:
    """Yield a SQLite connection with Row factory enabled."""
    conn = sqlite3.connect(DB_PATH, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def init_db() -> None:
    """Create the tickets table and helpful indexes if they do not exist."""
    with get_connection() as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS tickets (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                ticket_ref TEXT NOT NULL,
                subject TEXT,
                body TEXT NOT NULL,
                category TEXT NOT NULL,
                priority TEXT NOT NULL,
                sentiment TEXT NOT NULL,
                team TEXT NOT NULL,
                drafted_reply TEXT NOT NULL,
                created_at TEXT NOT NULL
            )
            """
        )
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_tickets_category ON tickets(category)"
        )
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_tickets_priority ON tickets(priority)"
        )
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_tickets_team ON tickets(team)"
        )


def _row_to_dict(row: sqlite3.Row) -> dict[str, Any]:
    return {
        "id": row["id"],
        "ticket_ref": row["ticket_ref"],
        "subject": row["subject"],
        "body": row["body"],
        "category": row["category"],
        "priority": row["priority"],
        "sentiment": row["sentiment"],
        "team": row["team"],
        "drafted_reply": row["drafted_reply"],
        "created_at": row["created_at"],
    }


def insert_ticket(ticket_data: dict[str, Any]) -> dict[str, Any]:
    """Insert a single triaged ticket record and return the persisted row."""
    created_at = ticket_data.get("created_at") or datetime.now(timezone.utc).isoformat()
    with get_connection() as conn:
        cursor = conn.execute(
            """
            INSERT INTO tickets (
                ticket_ref, subject, body, category, priority,
                sentiment, team, drafted_reply, created_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                ticket_data["ticket_ref"],
                ticket_data.get("subject"),
                ticket_data["body"],
                ticket_data["category"],
                ticket_data["priority"],
                ticket_data["sentiment"],
                ticket_data["team"],
                ticket_data["drafted_reply"],
                created_at,
            ),
        )
        row = conn.execute(
            "SELECT * FROM tickets WHERE id = ?", (cursor.lastrowid,)
        ).fetchone()
    return _row_to_dict(row)


def insert_tickets_batch(tickets_data: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Insert multiple triaged tickets in one transaction and return all saved rows."""
    if not tickets_data:
        return []

    inserted_ids: list[int] = []
    with get_connection() as conn:
        for ticket_data in tickets_data:
            created_at = (
                ticket_data.get("created_at") or datetime.now(timezone.utc).isoformat()
            )
            cursor = conn.execute(
                """
                INSERT INTO tickets (
                    ticket_ref, subject, body, category, priority,
                    sentiment, team, drafted_reply, created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    ticket_data["ticket_ref"],
                    ticket_data.get("subject"),
                    ticket_data["body"],
                    ticket_data["category"],
                    ticket_data["priority"],
                    ticket_data["sentiment"],
                    ticket_data["team"],
                    ticket_data["drafted_reply"],
                    created_at,
                ),
            )
            inserted_ids.append(cursor.lastrowid)

        placeholders = ",".join("?" for _ in inserted_ids)
        rows = conn.execute(
            f"SELECT * FROM tickets WHERE id IN ({placeholders}) ORDER BY id ASC",
            inserted_ids,
        ).fetchall()

    return [_row_to_dict(row) for row in rows]


def get_tickets(
    category: Optional[str] = None,
    priority: Optional[str] = None,
    team: Optional[str] = None,
) -> list[dict[str, Any]]:
    """Fetch stored tickets with optional exact-match filters, newest first."""
    clauses: list[str] = []
    params: list[str] = []

    if category:
        clauses.append("category = ?")
        params.append(category)
    if priority:
        clauses.append("priority = ?")
        params.append(priority)
    if team:
        clauses.append("team = ?")
        params.append(team)

    where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
    query = f"SELECT * FROM tickets {where_sql} ORDER BY id DESC"

    with get_connection() as conn:
        rows = conn.execute(query, params).fetchall()
    return [_row_to_dict(row) for row in rows]


def update_ticket_reply(ticket_id: int, drafted_reply: str) -> Optional[dict[str, Any]]:
    """Update the drafted_reply for a stored ticket and return the updated row."""
    with get_connection() as conn:
        conn.execute(
            "UPDATE tickets SET drafted_reply = ? WHERE id = ?",
            (drafted_reply, ticket_id),
        )
        row = conn.execute(
            "SELECT * FROM tickets WHERE id = ?", (ticket_id,)
        ).fetchone()
    return _row_to_dict(row) if row else None


def get_stats() -> dict[str, Any]:
    """Return ticket counts grouped by category and priority for Chart.js."""
    by_category = {cat: 0 for cat in CATEGORIES}
    by_priority = {pri: 0 for pri in PRIORITIES}

    with get_connection() as conn:
        total_row = conn.execute("SELECT COUNT(*) AS cnt FROM tickets").fetchone()
        cat_rows = conn.execute(
            "SELECT category, COUNT(*) AS cnt FROM tickets GROUP BY category"
        ).fetchall()
        pri_rows = conn.execute(
            "SELECT priority, COUNT(*) AS cnt FROM tickets GROUP BY priority"
        ).fetchall()

    for row in cat_rows:
        by_category[row["category"]] = row["cnt"]
    for row in pri_rows:
        by_priority[row["priority"]] = row["cnt"]

    return {
        "total": total_row["cnt"] if total_row else 0,
        "by_category": by_category,
        "by_priority": by_priority,
    }
