"""Episodic memory: SQLite store of every chat turn / agent run.

Schema is intentionally flat — one row per "turn" — so a future
"recall" agent can scan with simple SQL or vector-embed the rows
into qdrant lazily.

Privacy: set MEMORY_LOG_CONTENT=0 in .env to store only timestamps
and metadata, replacing input_text/output_text with empty strings.
The default is 1 (full content) because the whole point of a local
AI OS is "remember what I told my Jarvis." Your data stays on your
disk under data/memory/.

Logging is best-effort: any failure inside record_turn() is swallowed
so a corrupt DB or full disk never breaks a request.
"""
from __future__ import annotations

import datetime as dt
import json
import os
import sqlite3
from pathlib import Path
from typing import Any

DB_PATH = Path(os.getenv("MEMORY_DB_PATH", "/memory/episodic.sqlite"))
LOG_CONTENT = os.getenv("MEMORY_LOG_CONTENT", "1") not in ("0", "false", "False", "")

_SCHEMA = """
CREATE TABLE IF NOT EXISTS turns (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts TEXT NOT NULL,
    kind TEXT NOT NULL,
    actor TEXT,
    model TEXT,
    input_text TEXT,
    output_text TEXT,
    latency_ms INTEGER,
    meta_json TEXT
);
CREATE INDEX IF NOT EXISTS turns_ts ON turns(ts);
CREATE INDEX IF NOT EXISTS turns_kind_ts ON turns(kind, ts);
"""


def _ensure_schema() -> None:
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(DB_PATH) as conn:
        conn.executescript(_SCHEMA)


# Run at import time so the schema is ready before the first request.
try:
    _ensure_schema()
except Exception:
    # Don't crash the orchestrator over a memory-store init failure;
    # log_event() can still record this once the events module is up.
    pass


def record_turn(
    kind: str,
    actor: str | None = None,
    model: str | None = None,
    input_text: str = "",
    output_text: str = "",
    latency_ms: int = 0,
    meta: dict[str, Any] | None = None,
) -> int:
    """Insert a turn row. Returns the new id, or 0 on failure."""
    try:
        with sqlite3.connect(DB_PATH) as conn:
            cur = conn.execute(
                "INSERT INTO turns "
                "  (ts, kind, actor, model, input_text, output_text, latency_ms, meta_json) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    dt.datetime.now(dt.timezone.utc).isoformat(),
                    kind,
                    actor,
                    model,
                    input_text if LOG_CONTENT else "",
                    output_text if LOG_CONTENT else "",
                    int(latency_ms),
                    json.dumps(meta or {}, sort_keys=True),
                ),
            )
            return cur.lastrowid or 0
    except Exception:
        return 0


def recent_turns(
    kind: str | None = None,
    limit: int = 50,
) -> list[dict[str, Any]]:
    """Return the most recent rows (newest first), optionally filtered by kind."""
    try:
        with sqlite3.connect(DB_PATH) as conn:
            conn.row_factory = sqlite3.Row
            if kind:
                rows = conn.execute(
                    "SELECT * FROM turns WHERE kind = ? "
                    "ORDER BY id DESC LIMIT ?",
                    (kind, limit),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM turns ORDER BY id DESC LIMIT ?",
                    (limit,),
                ).fetchall()
            out: list[dict[str, Any]] = []
            for r in rows:
                d = dict(r)
                d["meta"] = json.loads(d.pop("meta_json") or "{}")
                out.append(d)
            return out
    except Exception:
        return []
