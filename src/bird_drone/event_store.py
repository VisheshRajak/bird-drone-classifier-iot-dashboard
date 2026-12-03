from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any


class EventStore:
    """Small local SQLite event store; deployments can replace this adapter."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        connection = self._connect()
        try:
            with connection:
                connection.execute(
                    """CREATE TABLE IF NOT EXISTS events (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        created_at TEXT NOT NULL,
                        severity TEXT NOT NULL,
                        category TEXT NOT NULL,
                        source TEXT NOT NULL,
                        message TEXT NOT NULL,
                        payload_json TEXT NOT NULL
                    )"""
                )
                connection.execute(
                    "CREATE INDEX IF NOT EXISTS idx_events_created_at ON events(created_at DESC)"
                )
        finally:
            connection.close()

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(self.path, timeout=10)

    def add(self, event: dict[str, Any]) -> None:
        payload = json.dumps(event, ensure_ascii=False, default=str)
        connection = self._connect()
        try:
            with connection:
                result = connection.execute(
                    """INSERT INTO events (created_at, severity, category, source, message, payload_json)
                       VALUES (?, ?, ?, ?, ?, ?)""",
                    (
                        str(event.get("created_at", "")),
                        str(event.get("severity", "info")),
                        str(event.get("category", "general")),
                        str(event.get("source", "unknown")),
                        str(event.get("message", ""))[:1000],
                        payload,
                    ),
                )
                event_id = int(result.lastrowid or 0)
                if event_id and event_id % 100 == 0:
                    connection.execute("DELETE FROM events WHERE id <= ?", (event_id - 100_000,))
        finally:
            connection.close()

    def recent(self, limit: int = 200) -> list[dict[str, Any]]:
        safe_limit = max(1, min(int(limit), 5000))
        connection = self._connect()
        try:
            rows = connection.execute(
                "SELECT payload_json FROM events ORDER BY id DESC LIMIT ?", (safe_limit,)
            ).fetchall()
        finally:
            connection.close()
        events = []
        for (payload,) in rows:
            try:
                value = json.loads(payload)
                if isinstance(value, dict):
                    events.append(value)
            except json.JSONDecodeError:
                continue
        return events
