"""SQLite store for incidents and raw events.

Two-table layout:
  incidents  — one row per incident; causal_chain, affected_systems, memory_refs
               stored as JSON arrays so no secondary tables are needed.
  events     — one row per ingested event, FK'd to incidents.

Designed for low-concurrency operational use. WAL mode keeps reads
non-blocking while the sweeper and ingest write concurrently.
"""
from __future__ import annotations

import json
import os
import sqlite3
import time
import uuid
from pathlib import Path
from typing import Any

DB_PATH = Path(os.getenv("CIE_DB_PATH", "/data/cie.sqlite"))

_SCHEMA = """
CREATE TABLE IF NOT EXISTS incidents (
    id              TEXT PRIMARY KEY,
    category        TEXT NOT NULL,
    status          TEXT NOT NULL DEFAULT 'open',
    severity        TEXT NOT NULL DEFAULT 'low',
    primary_component TEXT NOT NULL,
    affected_systems TEXT NOT NULL DEFAULT '[]',
    causal_chain    TEXT NOT NULL DEFAULT '[]',
    root_cause      TEXT,
    explanation     TEXT,
    memory_refs     TEXT NOT NULL DEFAULT '[]',
    created_at      REAL NOT NULL,
    updated_at      REAL NOT NULL,
    closed_at       REAL
);

CREATE TABLE IF NOT EXISTS events (
    id          TEXT PRIMARY KEY,
    incident_id TEXT NOT NULL,
    type        TEXT NOT NULL,
    source      TEXT NOT NULL,
    component   TEXT NOT NULL,
    severity    TEXT NOT NULL DEFAULT 'low',
    payload     TEXT NOT NULL DEFAULT '{}',
    ts          REAL NOT NULL,
    FOREIGN KEY (incident_id) REFERENCES incidents(id)
);

CREATE INDEX IF NOT EXISTS ev_incident ON events(incident_id, ts);
CREATE INDEX IF NOT EXISTS ev_ts ON events(ts);
CREATE INDEX IF NOT EXISTS inc_status_updated ON incidents(status, updated_at);
CREATE INDEX IF NOT EXISTS inc_component ON incidents(primary_component, status);
"""

_OPEN_WINDOW = 1800  # 30 min — events after this long quiet period start a new incident


def _connect() -> sqlite3.Connection:
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(DB_PATH, timeout=10, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    return conn


def init_db() -> None:
    with _connect() as c:
        c.executescript(_SCHEMA)


# ---------------------------------------------------------------------------
# Incident CRUD
# ---------------------------------------------------------------------------

def find_open_incident(category: str, component: str, since: float) -> dict | None:
    """Find the most-recently-updated open incident for this category+component."""
    with _connect() as c:
        row = c.execute(
            "SELECT * FROM incidents "
            "WHERE status='open' AND category=? AND primary_component=? AND updated_at>=? "
            "ORDER BY updated_at DESC LIMIT 1",
            (category, component, since),
        ).fetchone()
        return dict(row) if row else None


def create_incident(category: str, component: str, severity: str, ts: float) -> str:
    iid = str(uuid.uuid4())
    with _connect() as c:
        c.execute(
            "INSERT INTO incidents (id, category, status, severity, primary_component, created_at, updated_at) "
            "VALUES (?, ?, 'open', ?, ?, ?, ?)",
            (iid, category, severity, component, ts, ts),
        )
    return iid


def touch_incident(incident_id: str, severity: str, ts: float) -> None:
    """Bump updated_at and escalate severity if the new one is higher."""
    _sev_rank = {"low": 0, "medium": 1, "high": 2, "critical": 3}
    with _connect() as c:
        row = c.execute("SELECT severity FROM incidents WHERE id=?", (incident_id,)).fetchone()
        if not row:
            return
        current_rank = _sev_rank.get(row["severity"], 0)
        new_rank = _sev_rank.get(severity, 0)
        new_sev = severity if new_rank > current_rank else row["severity"]
        c.execute(
            "UPDATE incidents SET updated_at=?, severity=? WHERE id=?",
            (ts, new_sev, incident_id),
        )


def update_incident_analysis(
    incident_id: str,
    causal_chain: list[str],
    affected_systems: list[str],
    root_cause: str | None,
    memory_refs: list[dict] | None = None,
    explanation: str | None = None,
) -> None:
    with _connect() as c:
        c.execute(
            "UPDATE incidents SET causal_chain=?, affected_systems=?, root_cause=?, "
            "memory_refs=?, explanation=? WHERE id=?",
            (
                json.dumps(causal_chain),
                json.dumps(affected_systems),
                root_cause,
                json.dumps(memory_refs or []),
                explanation,
                incident_id,
            ),
        )


def close_incident(incident_id: str, ts: float) -> None:
    with _connect() as c:
        c.execute(
            "UPDATE incidents SET status='closed', closed_at=? WHERE id=?",
            (ts, incident_id),
        )


def get_incident(incident_id: str) -> dict | None:
    with _connect() as c:
        row = c.execute("SELECT * FROM incidents WHERE id=?", (incident_id,)).fetchone()
        if not row:
            return None
        d = dict(row)
        for key in ("causal_chain", "affected_systems", "memory_refs"):
            try:
                d[key] = json.loads(d[key] or "[]")
            except Exception:
                d[key] = []
        return d


def list_incidents(status: str | None = None, limit: int = 50) -> list[dict]:
    with _connect() as c:
        if status:
            rows = c.execute(
                "SELECT * FROM incidents WHERE status=? ORDER BY updated_at DESC LIMIT ?",
                (status, limit),
            ).fetchall()
        else:
            rows = c.execute(
                "SELECT * FROM incidents ORDER BY updated_at DESC LIMIT ?", (limit,)
            ).fetchall()
        out = []
        for row in rows:
            d = dict(row)
            for key in ("causal_chain", "affected_systems", "memory_refs"):
                try:
                    d[key] = json.loads(d[key] or "[]")
                except Exception:
                    d[key] = []
            out.append(d)
        return out


def stale_open_incidents(older_than: float) -> list[str]:
    """Return ids of open incidents with no activity since `older_than`."""
    with _connect() as c:
        rows = c.execute(
            "SELECT id FROM incidents WHERE status='open' AND updated_at < ?",
            (older_than,),
        ).fetchall()
        return [r["id"] for r in rows]


# ---------------------------------------------------------------------------
# Event CRUD
# ---------------------------------------------------------------------------

def add_event(
    incident_id: str,
    event_type: str,
    source: str,
    component: str,
    severity: str,
    payload: dict[str, Any],
    ts: float,
) -> str:
    eid = str(uuid.uuid4())
    with _connect() as c:
        c.execute(
            "INSERT INTO events (id, incident_id, type, source, component, severity, payload, ts) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            (eid, incident_id, event_type, source, component, severity, json.dumps(payload), ts),
        )
    return eid


def get_events_for_incident(incident_id: str) -> list[dict[str, Any]]:
    with _connect() as c:
        rows = c.execute(
            "SELECT * FROM events WHERE incident_id=? ORDER BY ts ASC",
            (incident_id,),
        ).fetchall()
        out = []
        for row in rows:
            d = dict(row)
            try:
                d["payload"] = json.loads(d["payload"] or "{}")
            except Exception:
                d["payload"] = {}
            out.append(d)
        return out


def stats() -> dict[str, int]:
    with _connect() as c:
        inc_total = c.execute("SELECT COUNT(*) FROM incidents").fetchone()[0]
        inc_open = c.execute("SELECT COUNT(*) FROM incidents WHERE status='open'").fetchone()[0]
        ev_total = c.execute("SELECT COUNT(*) FROM events").fetchone()[0]
    return {"incidents_total": inc_total, "incidents_open": inc_open, "events_total": ev_total}
