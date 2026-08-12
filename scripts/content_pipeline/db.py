"""SQLite state store for the content pipeline first slice.

Mirrors the connect-per-call, executescript-schema pattern already used
by orchestrator/memory/episodic.py, but does NOT swallow exceptions —
pipeline failures must be visible to the CLI driver, not silently
dropped."""
from __future__ import annotations

import datetime as dt
import os
import sqlite3
from pathlib import Path
from typing import Any

DEFAULT_DB_PATH = Path(__file__).resolve().parents[2] / "data" / "content" / "pipeline.sqlite"

_SCHEMA = """
CREATE TABLE IF NOT EXISTS runs (
    id TEXT PRIMARY KEY,
    topic TEXT NOT NULL,
    niche TEXT NOT NULL DEFAULT 'tech-ai-news',
    status TEXT NOT NULL,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS sources (
    run_id TEXT NOT NULL REFERENCES runs(id),
    source_index INTEGER NOT NULL,
    url_or_text TEXT NOT NULL,
    cleaned_text TEXT,
    ingested_at TEXT,
    PRIMARY KEY (run_id, source_index)
);

CREATE TABLE IF NOT EXISTS script (
    run_id TEXT NOT NULL REFERENCES runs(id),
    stage TEXT NOT NULL,
    content TEXT NOT NULL,
    created_at TEXT NOT NULL,
    PRIMARY KEY (run_id, stage)
);

CREATE TABLE IF NOT EXISTS scenes (
    run_id TEXT NOT NULL REFERENCES runs(id),
    scene_index INTEGER NOT NULL,
    narration_text TEXT NOT NULL,
    visual_prompt TEXT NOT NULL,
    media_type TEXT NOT NULL,
    job_id TEXT,
    asset_path TEXT,
    audio_path TEXT,
    subtitle_path TEXT,
    duration_seconds REAL,
    status TEXT NOT NULL,
    PRIMARY KEY (run_id, scene_index)
);

CREATE TABLE IF NOT EXISTS final_output (
    run_id TEXT PRIMARY KEY REFERENCES runs(id),
    video_path TEXT NOT NULL,
    sha256 TEXT NOT NULL,
    created_at TEXT NOT NULL
);
"""


def _now() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat()


# Every scenes column that update_scene is allowed to write, per the
# authoritative column list in _SCHEMA above. run_id/scene_index are
# deliberately excluded — they're the function's positional WHERE-clause
# parameters, never update targets. Column *names* here are trusted
# Python identifiers from call-site source; values are always
# parameterized below, so this only guards against a column name that
# didn't come from a literal kwarg in this codebase.
_ALLOWED_SCENE_UPDATE_COLUMNS = {
    "narration_text",
    "visual_prompt",
    "media_type",
    "job_id",
    "asset_path",
    "audio_path",
    "subtitle_path",
    "duration_seconds",
    "status",
}


def connect(db_path: Path | str | None = None) -> sqlite3.Connection:
    # Reads CONTENT_PIPELINE_DB fresh on every call (not a module-level
    # constant) so it responds correctly to monkeypatch.setenv() even
    # when this module was already imported by an earlier test file in
    # the same pytest session.
    if db_path is None:
        db_path = os.getenv("CONTENT_PIPELINE_DB", str(DEFAULT_DB_PATH))
    path = Path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path)
    conn.row_factory = sqlite3.Row
    conn.executescript(_SCHEMA)
    return conn


def create_run(conn: sqlite3.Connection, run_id: str, topic: str, niche: str) -> None:
    now = _now()
    conn.execute(
        "INSERT INTO runs (id, topic, niche, status, created_at, updated_at) "
        "VALUES (?, ?, ?, 'researching', ?, ?)",
        (run_id, topic, niche, now, now),
    )
    conn.commit()


def get_run(conn: sqlite3.Connection, run_id: str) -> dict[str, Any] | None:
    row = conn.execute("SELECT * FROM runs WHERE id = ?", (run_id,)).fetchone()
    return dict(row) if row else None


def update_run_status(conn: sqlite3.Connection, run_id: str, status: str) -> None:
    conn.execute(
        "UPDATE runs SET status = ?, updated_at = ? WHERE id = ?",
        (status, _now(), run_id),
    )
    conn.commit()


def add_source(conn: sqlite3.Connection, run_id: str, source_index: int, url_or_text: str) -> None:
    conn.execute(
        "INSERT INTO sources (run_id, source_index, url_or_text) VALUES (?, ?, ?)",
        (run_id, source_index, url_or_text),
    )
    conn.commit()


def get_sources(conn: sqlite3.Connection, run_id: str) -> list[dict[str, Any]]:
    rows = conn.execute(
        "SELECT * FROM sources WHERE run_id = ? ORDER BY source_index",
        (run_id,),
    ).fetchall()
    return [dict(r) for r in rows]


def save_source_cleaned_text(conn: sqlite3.Connection, run_id: str, source_index: int, cleaned_text: str) -> None:
    conn.execute(
        "UPDATE sources SET cleaned_text = ?, ingested_at = ? WHERE run_id = ? AND source_index = ?",
        (cleaned_text, _now(), run_id, source_index),
    )
    conn.commit()


def save_script_stage(conn: sqlite3.Connection, run_id: str, stage: str, content: str) -> None:
    conn.execute(
        "INSERT OR REPLACE INTO script (run_id, stage, content, created_at) VALUES (?, ?, ?, ?)",
        (run_id, stage, content, _now()),
    )
    conn.commit()


def get_script_stage(conn: sqlite3.Connection, run_id: str, stage: str) -> str | None:
    row = conn.execute(
        "SELECT content FROM script WHERE run_id = ? AND stage = ?",
        (run_id, stage),
    ).fetchone()
    return row["content"] if row else None


def save_scenes(conn: sqlite3.Connection, run_id: str, scenes: list[dict[str, Any]]) -> None:
    """Bulk-insert the storyboard's scenes. No-ops if scenes already exist
    for this run, so a resumed run can call this again safely."""
    existing = conn.execute(
        "SELECT COUNT(*) AS n FROM scenes WHERE run_id = ?", (run_id,)
    ).fetchone()["n"]
    if existing:
        return
    for scene in scenes:
        conn.execute(
            "INSERT INTO scenes "
            "  (run_id, scene_index, narration_text, visual_prompt, media_type, status) "
            "VALUES (?, ?, ?, ?, ?, 'pending')",
            (
                run_id, scene["index"], scene["narration_text"],
                scene["visual_prompt"], scene["media_type"],
            ),
        )
    conn.commit()


def get_scenes(conn: sqlite3.Connection, run_id: str) -> list[dict[str, Any]]:
    rows = conn.execute(
        "SELECT * FROM scenes WHERE run_id = ? ORDER BY scene_index",
        (run_id,),
    ).fetchall()
    return [dict(r) for r in rows]


def update_scene(conn: sqlite3.Connection, run_id: str, scene_index: int, **fields: Any) -> None:
    if not fields:
        return
    bad_columns = set(fields) - _ALLOWED_SCENE_UPDATE_COLUMNS
    if bad_columns:
        raise ValueError(
            f"update_scene got unexpected column(s) {sorted(bad_columns)!r}; "
            f"allowed columns are {sorted(_ALLOWED_SCENE_UPDATE_COLUMNS)!r}"
        )
    columns = ", ".join(f"{key} = ?" for key in fields)
    values = list(fields.values()) + [run_id, scene_index]
    conn.execute(
        f"UPDATE scenes SET {columns} WHERE run_id = ? AND scene_index = ?",
        values,
    )
    conn.commit()


def save_final_output(conn: sqlite3.Connection, run_id: str, video_path: str, sha256: str) -> None:
    conn.execute(
        "INSERT OR REPLACE INTO final_output (run_id, video_path, sha256, created_at) VALUES (?, ?, ?, ?)",
        (run_id, video_path, sha256, _now()),
    )
    conn.commit()


def get_final_output(conn: sqlite3.Connection, run_id: str) -> dict[str, Any] | None:
    row = conn.execute("SELECT * FROM final_output WHERE run_id = ?", (run_id,)).fetchone()
    return dict(row) if row else None
