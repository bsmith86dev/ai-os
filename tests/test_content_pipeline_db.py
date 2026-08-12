"""SQLite state store for the content pipeline."""

from __future__ import annotations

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
