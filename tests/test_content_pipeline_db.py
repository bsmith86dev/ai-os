"""SQLite state store for the content pipeline."""

from __future__ import annotations

import sqlite3
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import pytest

from content_pipeline import db  # noqa: E402


def test_create_and_get_run(tmp_path):
    conn = db.connect(tmp_path / "pipeline.sqlite")
    db.create_run(conn, "run-1", "Pi-hole 6 Released", "tech-ai-news")

    run = db.get_run(conn, "run-1")

    assert run["id"] == "run-1"
    assert run["topic"] == "Pi-hole 6 Released"
    assert run["niche"] == "tech-ai-news"
    assert run["status"] == "researching"
    assert db.get_run(conn, "missing") is None


def test_update_run_status(tmp_path):
    conn = db.connect(tmp_path / "pipeline.sqlite")
    db.create_run(conn, "run-1", "Topic", "tech-ai-news")

    db.update_run_status(conn, "run-1", "scripting")

    assert db.get_run(conn, "run-1")["status"] == "scripting"


def test_sources_round_trip_in_order(tmp_path):
    conn = db.connect(tmp_path / "pipeline.sqlite")
    db.create_run(conn, "run-1", "Topic", "tech-ai-news")
    db.add_source(conn, "run-1", 0, "https://example.com/a")
    db.add_source(conn, "run-1", 1, "pasted notes")

    sources = db.get_sources(conn, "run-1")

    assert [s["url_or_text"] for s in sources] == ["https://example.com/a", "pasted notes"]
    assert all(s["cleaned_text"] is None for s in sources)

    db.save_source_cleaned_text(conn, "run-1", 0, "cleaned article text")
    sources = db.get_sources(conn, "run-1")
    assert sources[0]["cleaned_text"] == "cleaned article text"
    assert sources[0]["ingested_at"] is not None
    assert sources[1]["cleaned_text"] is None


def test_script_stage_round_trip(tmp_path):
    conn = db.connect(tmp_path / "pipeline.sqlite")
    db.create_run(conn, "run-1", "Topic", "tech-ai-news")

    assert db.get_script_stage(conn, "run-1", "outline") is None

    db.save_script_stage(conn, "run-1", "outline", "1. intro\n2. body")
    db.save_script_stage(conn, "run-1", "outline", "revised outline")  # overwrite

    assert db.get_script_stage(conn, "run-1", "outline") == "revised outline"


def test_save_scenes_is_idempotent_for_resume(tmp_path):
    conn = db.connect(tmp_path / "pipeline.sqlite")
    db.create_run(conn, "run-1", "Topic", "tech-ai-news")
    scenes = [
        {"index": 0, "narration_text": "Hello", "visual_prompt": "a boat", "media_type": "video"},
        {"index": 1, "narration_text": "World", "visual_prompt": "a title card", "media_type": "image"},
    ]

    db.save_scenes(conn, "run-1", scenes)
    db.save_scenes(conn, "run-1", scenes)  # simulate a resumed run re-calling this

    stored = db.get_scenes(conn, "run-1")
    assert len(stored) == 2
    assert stored[0]["status"] == "pending"
    assert stored[1]["media_type"] == "image"


def test_update_scene_sets_arbitrary_fields(tmp_path):
    conn = db.connect(tmp_path / "pipeline.sqlite")
    db.create_run(conn, "run-1", "Topic", "tech-ai-news")
    db.save_scenes(conn, "run-1", [
        {"index": 0, "narration_text": "Hello", "visual_prompt": "a boat", "media_type": "video"},
    ])

    db.update_scene(conn, "run-1", 0, asset_path="/tmp/a.mp4", status="generated")

    scene = db.get_scenes(conn, "run-1")[0]
    assert scene["asset_path"] == "/tmp/a.mp4"
    assert scene["status"] == "generated"
    assert scene["duration_seconds"] is None


def test_final_output_round_trip(tmp_path):
    conn = db.connect(tmp_path / "pipeline.sqlite")
    db.create_run(conn, "run-1", "Topic", "tech-ai-news")

    assert db.get_final_output(conn, "run-1") is None

    db.save_final_output(conn, "run-1", "/data/content/output/run-1.mp4", "deadbeef")

    output = db.get_final_output(conn, "run-1")
    assert output["video_path"] == "/data/content/output/run-1.mp4"
    assert output["sha256"] == "deadbeef"


def test_connect_creates_parent_directory(tmp_path):
    nested = tmp_path / "nested" / "dir" / "pipeline.sqlite"

    db.connect(nested)

    assert nested.exists()


# --- M9: update_scene column allowlist -------------------------------

def test_update_scene_rejects_unexpected_column(tmp_path):
    """A bogus/unexpected kwarg must raise ValueError rather than being
    interpolated into the SQL string as a column name."""
    conn = db.connect(tmp_path / "pipeline.sqlite")
    db.create_run(conn, "run-1", "Topic", "tech-ai-news")
    db.save_scenes(conn, "run-1", [
        {"index": 0, "narration_text": "Hello", "visual_prompt": "a boat", "media_type": "video"},
    ])

    with pytest.raises(ValueError):
        db.update_scene(conn, "run-1", 0, **{"status = 'ready'; DROP TABLE scenes; --": "x"})


def test_update_scene_allowlist_covers_every_real_call_site(tmp_path):
    """Every column name any real call site in this codebase actually
    passes to update_scene must be in the allowlist — this is a guard
    against the allowlist itself being an incomplete fix, not just a test
    of the rejection path."""
    conn = db.connect(tmp_path / "pipeline.sqlite")
    db.create_run(conn, "run-1", "Topic", "tech-ai-news")
    db.save_scenes(conn, "run-1", [
        {"index": 0, "narration_text": "Hello", "visual_prompt": "a boat", "media_type": "video"},
    ])

    # Mirrors every update_scene(...) call site in scripts/run-content-pipeline.
    db.update_scene(conn, "run-1", 0, job_id="job-1", status="submitted")
    db.update_scene(conn, "run-1", 0, status="error", job_id=None)
    db.update_scene(conn, "run-1", 0, asset_path="/tmp/a.mp4", status="generated")
    db.update_scene(conn, "run-1", 0, audio_path="/tmp/a.wav", duration_seconds=4.0, status="voiced")
    db.update_scene(conn, "run-1", 0, subtitle_path="/tmp/s.json", status="ready")

    scene = db.get_scenes(conn, "run-1")[0]
    assert scene["status"] == "ready"
    assert scene["subtitle_path"] == "/tmp/s.json"


# --- persisted quality profiles and legacy progress migration ---------

def _create_legacy_database(path: Path) -> tuple[bytes, bytes, bytes]:
    """Create the pre-profile schema with both complete and pending work."""
    asset_path = b"legacy/asset\x00\xff.mp4"
    audio_path = b"legacy/audio\x00\xfe.wav"
    subtitle_path = b"legacy/subtitle\x00\xfd.json"
    conn = sqlite3.connect(path)
    conn.executescript("""
        CREATE TABLE runs (
            id TEXT PRIMARY KEY,
            topic TEXT NOT NULL,
            niche TEXT NOT NULL DEFAULT 'tech-ai-news',
            status TEXT NOT NULL,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL
        );
        CREATE TABLE scenes (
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
        PRAGMA user_version = 0;
    """)
    conn.execute(
        "INSERT INTO runs VALUES (?, ?, ?, ?, ?, ?)",
        ("legacy-run", "A legacy topic", "tech-ai-news", "generating", "old-created", "old-updated"),
    )
    conn.execute(
        "INSERT INTO scenes VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        ("legacy-run", 0, "finished", "legacy visual", "video", "old-job", asset_path,
         audio_path, subtitle_path, 2.5, "ready"),
    )
    conn.execute(
        "INSERT INTO scenes VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        ("legacy-run", 1, "waiting", "pending visual", "image", None, None,
         None, None, None, "pending"),
    )
    conn.commit()
    conn.close()
    return asset_path, audio_path, subtitle_path


def _user_version(conn: sqlite3.Connection) -> int:
    return conn.execute("PRAGMA user_version").fetchone()[0]


def test_create_run_snapshots_resolved_quality_profile(tmp_path):
    """Changing a registry value after creation must not change this run's stored backend contract."""
    conn = db.connect(tmp_path / "pipeline.sqlite")

    db.create_run(conn, "polished-run", "Topic", "tech-ai-news", quality_profile="polished")

    run = db.get_run(conn, "polished-run")
    assert run["quality_profile"] == "polished"
    assert run["narration_backend"] == "xtts-v2"
    assert run["voice_profile_id"] == "self_natural"
    assert run["image_workflow"] == "flux_cinematic_16x9.json"
    assert run["hero_video_preset"] == "quality-i2v"
    assert run["prompt_contract_version"] == "cinematic-photoreal-v1"


def test_connect_migrates_legacy_rows_once_without_rewriting_artifacts(tmp_path):
    """Dropping profile/progress columns must preserve old run and scene state while backfilling it."""
    path = tmp_path / "legacy.sqlite"
    asset_path, audio_path, subtitle_path = _create_legacy_database(path)

    before = sqlite3.connect(path)
    assert _user_version(before) == 0
    before.close()

    conn = db.connect(path)
    run = db.get_run(conn, "legacy-run")
    completed, incomplete = db.get_scenes(conn, "legacy-run")

    assert _user_version(conn) == 1
    assert run["quality_profile"] == "fast"
    assert run["narration_backend"] == "kokoro"
    assert run["image_workflow"] == "sdxl_txt2img.json"
    assert run["hero_video_preset"] == "fast"
    assert run["prompt_contract_version"] == "legacy-v1"
    assert completed["narration_status"] == "done"
    assert completed["anchor_status"] == "done"
    assert completed["subtitle_status"] == "done"
    assert incomplete["narration_status"] == "pending"
    assert completed["asset_path"] == asset_path
    assert completed["audio_path"] == audio_path
    assert completed["subtitle_path"] == subtitle_path
    assert completed["job_id"] == "old-job"
    assert completed["status"] == "ready"
    assert incomplete["status"] == "pending"

    conn.close()
    reconnected = db.connect(path)
    assert _user_version(reconnected) == 1
    assert db.get_run(reconnected, "legacy-run") == run
    assert db.get_scenes(reconnected, "legacy-run") == [completed, incomplete]


def test_connect_rolls_back_profile_migration_when_an_alter_is_denied(tmp_path, monkeypatch):
    """A mid-migration database failure must leave neither columns nor version half-applied."""
    path = tmp_path / "legacy.sqlite"
    _create_legacy_database(path)
    real_connect = sqlite3.connect

    def denied_after_first_alter(*args, **kwargs):
        conn = real_connect(*args, **kwargs)
        alter_count = 0

        def deny_second_alter(action, arg1, arg2, database, source):
            nonlocal alter_count
            if action == sqlite3.SQLITE_ALTER_TABLE:
                alter_count += 1
                if alter_count == 2:
                    return sqlite3.SQLITE_DENY
            return sqlite3.SQLITE_OK

        conn.set_authorizer(deny_second_alter)
        return conn

    monkeypatch.setattr(db.sqlite3, "connect", denied_after_first_alter)

    with pytest.raises(sqlite3.DatabaseError, match="not authorized"):
        db.connect(path)

    conn = real_connect(path)
    assert _user_version(conn) == 0
    assert {row[1] for row in conn.execute("PRAGMA table_info(runs)")} == {
        "id", "topic", "niche", "status", "created_at", "updated_at",
    }
    assert {row[1] for row in conn.execute("PRAGMA table_info(scenes)")} == {
        "run_id", "scene_index", "narration_text", "visual_prompt", "media_type", "job_id",
        "asset_path", "audio_path", "subtitle_path", "duration_seconds", "status",
    }


def test_update_scene_accepts_all_profile_progress_columns(tmp_path):
    """A future-stage progress write must not be rejected by the SQL-column safety gate."""
    conn = db.connect(tmp_path / "pipeline.sqlite")
    db.create_run(conn, "run-1", "Topic", "tech-ai-news")
    db.save_scenes(conn, "run-1", [
        {"index": 0, "narration_text": "Hello", "visual_prompt": "a boat", "media_type": "video"},
    ])

    fields = {
        "narration_status": "done",
        "subtitle_status": "done",
        "anchor_status": "done",
        "motion_status": "submitted",
        "anchor_job_id": "anchor-1",
        "motion_job_id": "motion-1",
        "anchor_path": "/tmp/anchor.png",
        "motion_path": "/tmp/motion.mp4",
        "anchor_ref_json": '{"reference":"anchor-1"}',
        "visual_seed": 42,
        "hero_motion": 1,
        "motion_style": "dolly-in",
    }
    db.update_scene(conn, "run-1", 0, **fields)

    scene = db.get_scenes(conn, "run-1")[0]
    for column, value in fields.items():
        assert scene[column] == value
