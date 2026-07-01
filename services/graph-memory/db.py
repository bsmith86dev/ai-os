"""SQLite graph store for the graph-memory service.

Two tables — nodes and edges — kept deliberately simple so the whole
"second brain" graph lives in one file under data/graph-memory/ and
survives container restarts.

Schema notes:
  - nodes.id is a stable, lowercased slug derived from the entity text,
    so re-ingesting the same concept reinforces the existing node rather
    than spawning duplicates (INSERT ... ON CONFLICT bumps importance).
  - edges are deduplicated on (from_id, relation, to_id); a repeat sighting
    bumps the edge weight instead of inserting a parallel edge.
  - created_at / updated_at are unix epoch seconds so the orchestrator's
    fusion layer can apply recency decay without parsing timestamps.
"""
from __future__ import annotations

import os
import sqlite3
import time
from pathlib import Path

DB_PATH = Path(os.getenv("GRAPH_DB_PATH", "/data/graph.sqlite"))

_SCHEMA = """
CREATE TABLE IF NOT EXISTS nodes (
    id          TEXT PRIMARY KEY,
    type        TEXT NOT NULL DEFAULT 'concept',
    text        TEXT NOT NULL,
    importance  REAL NOT NULL DEFAULT 0.5,
    mentions    INTEGER NOT NULL DEFAULT 1,
    created_at  REAL NOT NULL,
    updated_at  REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS edges (
    from_id     TEXT NOT NULL,
    relation    TEXT NOT NULL,
    to_id       TEXT NOT NULL,
    weight      REAL NOT NULL DEFAULT 1.0,
    created_at  REAL NOT NULL,
    updated_at  REAL NOT NULL,
    PRIMARY KEY (from_id, relation, to_id)
);

CREATE INDEX IF NOT EXISTS edges_from ON edges(from_id);
CREATE INDEX IF NOT EXISTS edges_to   ON edges(to_id);
CREATE INDEX IF NOT EXISTS nodes_text ON nodes(text);
"""


def connect() -> sqlite3.Connection:
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(DB_PATH, timeout=10)
    conn.row_factory = sqlite3.Row
    # WAL lets the read endpoints stay responsive while ingest writes.
    conn.execute("PRAGMA journal_mode=WAL")
    return conn


def init_db() -> None:
    with connect() as conn:
        conn.executescript(_SCHEMA)


def now() -> float:
    return time.time()
