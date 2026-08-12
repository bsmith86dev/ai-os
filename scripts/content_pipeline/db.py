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

from content_pipeline.profiles import get_profile

DEFAULT_DB_PATH = Path(__file__).resolve().parents[2] / "data" / "content" / "pipeline.sqlite"

_SCHEMA_VERSION = 1

_SCHEMA = """
CREATE TABLE IF NOT EXISTS runs (
    id TEXT PRIMARY KEY,
    topic TEXT NOT NULL,
    niche TEXT NOT NULL DEFAULT 'tech-ai-news',
    status TEXT NOT NULL,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    quality_profile TEXT,
    narration_backend TEXT,
    voice_profile_id TEXT,
    image_workflow TEXT,
    hero_video_preset TEXT,
    prompt_contract_version TEXT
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
    narration_status TEXT,
    subtitle_status TEXT,
    anchor_status TEXT,
    motion_status TEXT,
    anchor_job_id TEXT,
    motion_job_id TEXT,
    anchor_path TEXT,
    motion_path TEXT,
    anchor_ref_json TEXT,
    visual_seed INTEGER,
    hero_motion INTEGER,
    motion_style TEXT,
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


def _has_column(conn: sqlite3.Connection, table: str, column: str) -> bool:
    return any(row[1] == column for row in conn.execute(f"PRAGMA table_info({table})"))


def _add_missing_columns(
    conn: sqlite3.Connection,
    table: str,
    columns: tuple[tuple[str, str], ...],
) -> None:
    for column, definition in columns:
        # Re-inspect immediately before every ALTER so an interrupted or
        # partially applied historical migration remains safely additive.
        if not _has_column(conn, table, column):
            conn.execute(f"ALTER TABLE {table} ADD COLUMN {column} {definition}")


def _migrate(conn: sqlite3.Connection) -> None:
    version = conn.execute("PRAGMA user_version").fetchone()[0]
    if version >= _SCHEMA_VERSION:
        return

    fast = get_profile("fast")
    conn.execute("BEGIN")
    try:
        _add_missing_columns(conn, "runs", _RUN_PROFILE_COLUMNS)
        _add_missing_columns(conn, "scenes", _SCENE_PROGRESS_COLUMNS)
        conn.execute(
            """
            UPDATE runs
            SET quality_profile = COALESCE(quality_profile, ?),
                narration_backend = COALESCE(narration_backend, ?),
                voice_profile_id = COALESCE(voice_profile_id, ?),
                image_workflow = COALESCE(image_workflow, ?),
                hero_video_preset = COALESCE(hero_video_preset, ?),
                prompt_contract_version = COALESCE(prompt_contract_version, ?)
            """,
            (
                fast.name,
                fast.narration_backend,
                fast.voice_profile_id,
                fast.image_workflow,
                fast.hero_video_preset,
                fast.prompt_contract_version,
            ),
        )
        conn.execute(
            "UPDATE scenes SET narration_status = CASE WHEN audio_path IS NULL THEN 'pending' ELSE 'done' END "
            "WHERE narration_status IS NULL"
        )
        conn.execute(
            "UPDATE scenes SET subtitle_status = CASE WHEN subtitle_path IS NULL THEN 'pending' ELSE 'done' END "
            "WHERE subtitle_status IS NULL"
        )
        conn.execute(
            "UPDATE scenes SET anchor_status = CASE WHEN asset_path IS NULL THEN 'pending' ELSE 'done' END "
            "WHERE anchor_status IS NULL"
        )
        conn.execute("UPDATE scenes SET motion_status = 'pending' WHERE motion_status IS NULL")
        conn.execute(
            "UPDATE scenes SET anchor_path = asset_path "
            "WHERE anchor_path IS NULL AND asset_path IS NOT NULL"
        )
        conn.execute(f"PRAGMA user_version = {_SCHEMA_VERSION}")
    except Exception:
        conn.rollback()
        raise
    else:
        conn.commit()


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
    "narration_status",
    "subtitle_status",
    "anchor_status",
    "motion_status",
    "anchor_job_id",
    "motion_job_id",
    "anchor_path",
    "motion_path",
    "anchor_ref_json",
    "visual_seed",
    "hero_motion",
    "motion_style",
}

_RUN_PROFILE_COLUMNS = (
    ("quality_profile", "TEXT"),
    ("narration_backend", "TEXT"),
    ("voice_profile_id", "TEXT"),
    ("image_workflow", "TEXT"),
    ("hero_video_preset", "TEXT"),
    ("prompt_contract_version", "TEXT"),
)

_SCENE_PROGRESS_COLUMNS = (
    ("narration_status", "TEXT"),
    ("subtitle_status", "TEXT"),
    ("anchor_status", "TEXT"),
    ("motion_status", "TEXT"),
    ("anchor_job_id", "TEXT"),
    ("motion_job_id", "TEXT"),
    ("anchor_path", "TEXT"),
    ("motion_path", "TEXT"),
    ("anchor_ref_json", "TEXT"),
    ("visual_seed", "INTEGER"),
    ("hero_motion", "INTEGER"),
    ("motion_style", "TEXT"),
)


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
    _migrate(conn)
    return conn


def create_run(
    conn: sqlite3.Connection,
    run_id: str,
    topic: str,
    niche: str,
    *,
    quality_profile: str = "fast",
) -> None:
    profile = get_profile(quality_profile)
    now = _now()
    conn.execute(
        """
        INSERT INTO runs (
            id, topic, niche, status, created_at, updated_at,
            quality_profile, narration_backend, voice_profile_id,
            image_workflow, hero_video_preset, prompt_contract_version
        ) VALUES (?, ?, ?, 'researching', ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            run_id,
            topic,
            niche,
            now,
            now,
            profile.name,
            profile.narration_backend,
            profile.voice_profile_id,
            profile.image_workflow,
            profile.hero_video_preset,
            profile.prompt_contract_version,
        ),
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
            "  (run_id, scene_index, narration_text, visual_prompt, media_type, status, "
            "   narration_status, subtitle_status, anchor_status, motion_status) "
            "VALUES (?, ?, ?, ?, ?, 'pending', 'pending', 'pending', 'pending', 'pending')",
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
