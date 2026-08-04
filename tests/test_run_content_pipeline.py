"""CLI driver: sequences all stages, and correctly skips already-completed
stages/scenes when resuming."""

from __future__ import annotations

import importlib.machinery
import importlib.util
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from content_pipeline import db  # noqa: E402


@pytest.fixture
def driver(monkeypatch, tmp_path):
    monkeypatch.setenv("CONTENT_PIPELINE_DB", str(tmp_path / "pipeline.sqlite"))
    path = ROOT / "scripts" / "run-content-pipeline"
    loader = importlib.machinery.SourceFileLoader("aios_test_run_content_pipeline", str(path))
    spec = importlib.util.spec_from_loader("aios_test_run_content_pipeline", loader)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setattr(module, "OUTPUT_DIR", tmp_path / "output")
    monkeypatch.setattr(module, "WORK_DIR_ROOT", tmp_path / "work")
    return module


def _stub_all_stages(monkeypatch, driver_module, *, scenes=None):
    scenes = scenes or [
        {"index": 0, "narration_text": "Hi.", "visual_prompt": "a boat", "media_type": "video", "duration_hint_seconds": 5.0},
    ]

    def fake_gather_sources(base, conn, run_id):
        # Write through to the DB like the real research.gather_sources
        # does, not just return a value — a fixture that only returns
        # values without persisting cleaned_text leaves the DB in a state
        # no real run could produce, which is exactly what let 4 of 6
        # _resume_point mutants survive (see I5 in the final review).
        cleaned = []
        for source in db.get_sources(conn, run_id):
            if source["cleaned_text"] is None:
                db.save_source_cleaned_text(conn, run_id, source["source_index"], "source text")
            cleaned.append("source text")
        return cleaned

    def fake_run_script_chain(base, conn, run_id, topic, texts):
        # Same write-through requirement as above, for the script chain's
        # three persisted stages (only "polish" is load-bearing for
        # _resume_point, but persist all three to mirror the real chain).
        db.save_script_stage(conn, run_id, "outline", "outline")
        db.save_script_stage(conn, run_id, "expand", "expanded")
        db.save_script_stage(conn, run_id, "polish", "polished script")
        return "polished script"

    monkeypatch.setattr(driver_module.research, "gather_sources", fake_gather_sources)
    monkeypatch.setattr(driver_module.script_stages, "run_script_chain", fake_run_script_chain)
    monkeypatch.setattr(driver_module.storyboard, "generate_storyboard", lambda base, script: scenes)
    monkeypatch.setattr(
        driver_module.assets, "submit_job",
        lambda base, media_type, prompt, **kw: "job-1",
    )
    monkeypatch.setattr(
        driver_module.assets, "poll_job",
        lambda base, job_id, **kw: {
            "status": "done",
            "result": {"host_paths": ["data/comfyui/ComfyUI/output/x.png"]},
        },
    )
    monkeypatch.setattr(
        driver_module.narration, "synthesize_scene_audio",
        lambda base, text, path, **kw: (Path(path).write_bytes(b"wav"), 4.0)[1],
    )
    monkeypatch.setattr(
        driver_module.subtitles, "transcribe_scene",
        lambda base, path: [{"start": 0.0, "end": 1.0, "text": "Hi."}],
    )
    monkeypatch.setattr(
        driver_module.assembly, "assemble_video",
        lambda scenes, work_dir, output_path: (Path(output_path).write_bytes(b"final-mp4"), Path(output_path))[1],
    )


def test_full_run_reaches_done(monkeypatch, driver):
    _stub_all_stages(monkeypatch, driver)

    exit_code = driver.main(["--topic", "Pi-hole 6 Released", "--source", "https://example.com/a"])

    assert exit_code == 0
    conn = db.connect()
    runs = conn.execute("SELECT id, status FROM runs").fetchall()
    assert len(runs) == 1
    assert runs[0]["status"] == "done"
    output = db.get_final_output(conn, runs[0]["id"])
    assert output is not None
    assert Path(output["video_path"]).exists()


def test_resume_skips_already_completed_stages(monkeypatch, driver):
    _stub_all_stages(monkeypatch, driver)
    conn = db.connect()
    run_id = "existing-run"
    db.create_run(conn, run_id, "Topic", "tech-ai-news")
    db.add_source(conn, run_id, 0, "https://example.com/a")
    db.save_source_cleaned_text(conn, run_id, 0, "already cleaned")
    db.save_script_stage(conn, run_id, "polish", "already polished")
    db.update_run_status(conn, run_id, "storyboarding")

    def fail(*a, **kw):
        raise AssertionError("should not re-run a completed stage")

    monkeypatch.setattr(driver.research, "gather_sources", fail)
    monkeypatch.setattr(driver.script_stages, "run_script_chain", fail)

    exit_code = driver.main(["--resume", run_id])

    assert exit_code == 0
    assert db.get_run(conn, run_id)["status"] == "done"


def _seed_generating_run(conn, run_id):
    db.create_run(conn, run_id, "Topic", "tech-ai-news")
    db.add_source(conn, run_id, 0, "https://example.com/a")
    db.save_source_cleaned_text(conn, run_id, 0, "already cleaned")
    db.save_script_stage(conn, run_id, "polish", "already polished")
    db.save_scenes(
        conn, run_id,
        [{"index": 0, "narration_text": "Hi.", "visual_prompt": "a boat", "media_type": "video"}],
    )
    db.update_run_status(conn, run_id, "generating")


def test_scene_job_terminal_error_persists_error_and_clears_job_id(monkeypatch, driver):
    """C1: a scene whose job reaches a terminal-but-failed status (e.g.
    'error', not a timeout) must be persisted with status='error' and
    job_id=None — not left pinned at 'submitted' pointing at a job that
    will never become 'done'."""
    _stub_all_stages(monkeypatch, driver)
    conn = db.connect()
    run_id = "existing-run"
    _seed_generating_run(conn, run_id)

    monkeypatch.setattr(driver.assets, "submit_job", lambda base, media_type, prompt, **kw: "job-DEAD")
    monkeypatch.setattr(
        driver.assets, "poll_job",
        lambda base, job_id, **kw: {"status": "error", "error": "ComfyUI node error"},
    )

    exit_code = driver.main(["--resume", run_id])

    assert exit_code == 1
    scene = conn.execute(
        "SELECT status, job_id FROM scenes WHERE run_id = ? AND scene_index = 0", (run_id,)
    ).fetchone()
    assert scene["status"] == "error"
    assert scene["job_id"] is None


def test_resume_after_terminal_error_resubmits_new_job_not_dead_one(monkeypatch, driver):
    """C1: after a scene lands at status='error' (job-DEAD), --resume must
    submit a brand-new job for that scene rather than looping forever on
    the corpse job — this is the exact live-repro sequence from the final
    review (attempt1/2/3 all stuck re-polling job-DEAD)."""
    _stub_all_stages(monkeypatch, driver)
    conn = db.connect()
    run_id = "existing-run"
    _seed_generating_run(conn, run_id)

    monkeypatch.setattr(driver.assets, "submit_job", lambda base, media_type, prompt, **kw: "job-DEAD")
    monkeypatch.setattr(
        driver.assets, "poll_job",
        lambda base, job_id, **kw: {"status": "error", "error": "ComfyUI node error"},
    )
    exit_code = driver.main(["--resume", run_id])
    assert exit_code == 1
    scene = conn.execute(
        "SELECT status, job_id FROM scenes WHERE run_id = ? AND scene_index = 0", (run_id,)
    ).fetchone()
    assert scene["status"] == "error" and scene["job_id"] is None

    submit_calls = []

    def fresh_submit(base, media_type, prompt, **kw):
        submit_calls.append((media_type, prompt))
        return "job-NEW"

    polled_job_ids = []

    def fresh_poll(base, job_id, **kw):
        polled_job_ids.append(job_id)
        return {"status": "done", "result": {"host_paths": ["data/comfyui/ComfyUI/output/x.png"]}}

    monkeypatch.setattr(driver.assets, "submit_job", fresh_submit)
    monkeypatch.setattr(driver.assets, "poll_job", fresh_poll)

    exit_code = driver.main(["--resume", run_id])

    assert exit_code == 0
    assert len(submit_calls) == 1  # exactly one fresh submission — not stuck looping
    assert polled_job_ids == ["job-NEW"]  # polled the new job, never the dead one
    assert db.get_run(conn, run_id)["status"] == "done"


def test_scene_poll_timeout_leaves_scene_submitted_with_job_id_intact(monkeypatch, driver):
    """C1's critical distinction: a TimeoutError from poll_job (job still
    running, just slow) must NOT be treated as a terminal failure — the
    scene must stay at 'submitted' with its job_id intact so --resume
    keeps polling the same still-running job instead of resubmitting a
    duplicate."""
    _stub_all_stages(monkeypatch, driver)
    conn = db.connect()
    run_id = "existing-run"
    _seed_generating_run(conn, run_id)
    db.update_scene(conn, run_id, 0, job_id="job-slow", status="submitted")

    def fail_submit(*a, **kw):
        raise AssertionError("must not resubmit while poll is merely timing out")

    def timeout_poll(base, job_id, **kw):
        raise TimeoutError(f"job {job_id} did not finish within the timeout")

    monkeypatch.setattr(driver.assets, "submit_job", fail_submit)
    monkeypatch.setattr(driver.assets, "poll_job", timeout_poll)

    exit_code = driver.main(["--resume", run_id])

    assert exit_code == 1
    scene = conn.execute(
        "SELECT status, job_id FROM scenes WHERE run_id = ? AND scene_index = 0", (run_id,)
    ).fetchone()
    assert scene["status"] == "submitted"
    assert scene["job_id"] == "job-slow"


def test_relative_host_path_resolved_to_absolute_under_repo_root(monkeypatch, driver):
    """I3: host_paths from the job system are relative by design
    (COMFY_OUTPUT_HOST_DIR defaults to a repo-relative path); the driver
    must resolve them against REPO_ROOT before persisting asset_path, so
    the CLI isn't silently cwd-dependent by the time ffmpeg reads it."""
    _stub_all_stages(monkeypatch, driver)

    exit_code = driver.main(["--topic", "Topic", "--source", "notes"])

    assert exit_code == 0
    conn = db.connect()
    run_id = conn.execute("SELECT id FROM runs").fetchone()["id"]
    scene = conn.execute(
        "SELECT asset_path FROM scenes WHERE run_id = ? AND scene_index = 0", (run_id,)
    ).fetchone()
    asset_path = Path(scene["asset_path"])
    assert asset_path.is_absolute()
    assert asset_path == (driver.REPO_ROOT / "data/comfyui/ComfyUI/output/x.png").resolve()


def test_absolute_host_path_left_unchanged(monkeypatch, driver):
    """I3 corollary: an already-absolute host_path (e.g. a video worker
    result under an absolute verified-output dir) must not be mangled by
    the REPO_ROOT-anchoring logic."""
    absolute_path = str((Path(driver.REPO_ROOT) / "data" / "video" / "verified" / "clip.mp4").resolve())
    _stub_all_stages(monkeypatch, driver)
    monkeypatch.setattr(
        driver.assets, "poll_job",
        lambda base, job_id, **kw: {"status": "done", "result": {"host_paths": [absolute_path]}},
    )

    exit_code = driver.main(["--topic", "Topic", "--source", "notes"])

    assert exit_code == 0
    conn = db.connect()
    run_id = conn.execute("SELECT id FROM runs").fetchone()["id"]
    scene = conn.execute(
        "SELECT asset_path FROM scenes WHERE run_id = ? AND scene_index = 0", (run_id,)
    ).fetchone()
    assert scene["asset_path"] == absolute_path


# --- I5: direct, table-driven unit tests for _resume_point ------------
#
# These seed a DB connection into each of the five documented states and
# assert the exact returned string. This (not _stub_all_stages'
# end-to-end runs) is what actually kills a broken _resume_point: the
# final review found 4 of 6 mutants of this function (hardcoding the
# return to "researching"/"scripting"/"storyboarding"/"generating")
# survived the old end-to-end-only test suite undetected.

def test_resume_point_sources_uncleaned(driver):
    conn = db.connect()
    run_id = "r-uncleaned"
    db.create_run(conn, run_id, "Topic", "tech-ai-news")
    db.add_source(conn, run_id, 0, "https://example.com/a")

    assert driver._resume_point(conn, run_id) == "researching"


def test_resume_point_no_polish_row(driver):
    conn = db.connect()
    run_id = "r-no-polish"
    db.create_run(conn, run_id, "Topic", "tech-ai-news")
    db.add_source(conn, run_id, 0, "https://example.com/a")
    db.save_source_cleaned_text(conn, run_id, 0, "cleaned")

    assert driver._resume_point(conn, run_id) == "scripting"


def test_resume_point_no_scenes(driver):
    conn = db.connect()
    run_id = "r-no-scenes"
    db.create_run(conn, run_id, "Topic", "tech-ai-news")
    db.add_source(conn, run_id, 0, "https://example.com/a")
    db.save_source_cleaned_text(conn, run_id, 0, "cleaned")
    db.save_script_stage(conn, run_id, "polish", "polished")

    assert driver._resume_point(conn, run_id) == "storyboarding"


def test_resume_point_some_scene_not_ready(driver):
    conn = db.connect()
    run_id = "r-scene-not-ready"
    db.create_run(conn, run_id, "Topic", "tech-ai-news")
    db.add_source(conn, run_id, 0, "https://example.com/a")
    db.save_source_cleaned_text(conn, run_id, 0, "cleaned")
    db.save_script_stage(conn, run_id, "polish", "polished")
    db.save_scenes(
        conn, run_id,
        [
            {"index": 0, "narration_text": "Hi.", "visual_prompt": "a boat", "media_type": "video"},
            {"index": 1, "narration_text": "Bye.", "visual_prompt": "a car", "media_type": "video"},
        ],
    )
    db.update_scene(conn, run_id, 0, status="ready")
    # scene 1 is left at its default "pending" status.

    assert driver._resume_point(conn, run_id) == "generating"


def test_resume_point_all_ready(driver):
    conn = db.connect()
    run_id = "r-all-ready"
    db.create_run(conn, run_id, "Topic", "tech-ai-news")
    db.add_source(conn, run_id, 0, "https://example.com/a")
    db.save_source_cleaned_text(conn, run_id, 0, "cleaned")
    db.save_script_stage(conn, run_id, "polish", "polished")
    db.save_scenes(
        conn, run_id,
        [{"index": 0, "narration_text": "Hi.", "visual_prompt": "a boat", "media_type": "video"}],
    )
    db.update_scene(conn, run_id, 0, status="ready")

    assert driver._resume_point(conn, run_id) == "assembling"


def test_missing_topic_and_resume_is_an_argument_error(driver, capsys):
    with pytest.raises(SystemExit) as exc_info:
        driver.main([])
    assert exc_info.value.code == 2


def test_resume_unknown_run_id_exits_with_error(driver, capsys):
    exit_code = driver.main(["--resume", "no-such-run"])

    assert exit_code == 1
    assert "no such run" in capsys.readouterr().err


def test_stage_failure_marks_run_error_and_prints_resume_hint(monkeypatch, driver, capsys):
    _stub_all_stages(monkeypatch, driver)
    monkeypatch.setattr(
        driver.storyboard, "generate_storyboard",
        lambda base, script: (_ for _ in ()).throw(ValueError("bad storyboard JSON")),
    )

    exit_code = driver.main(["--topic", "Topic", "--source", "notes"])

    assert exit_code == 1
    stderr = capsys.readouterr().err
    assert "bad storyboard JSON" in stderr
    assert "--resume" in stderr
    conn = db.connect()
    row = conn.execute("SELECT status FROM runs").fetchone()
    assert row["status"] == "error"


def test_resume_after_error_reaches_done(monkeypatch, driver):
    """A run that fails partway (status == 'error') must be resumable: the
    driver derives the true resume point from persisted DB state instead of
    trusting the 'error' status string, which matches none of the
    _run_*_stage skip-checks."""
    _stub_all_stages(monkeypatch, driver)
    call_count = {"n": 0}

    def flaky_submit(base, media_type, prompt, **kw):
        call_count["n"] += 1
        if call_count["n"] == 1:
            raise RuntimeError("orchestrator unreachable")
        return "job-1"

    monkeypatch.setattr(driver.assets, "submit_job", flaky_submit)

    exit_code = driver.main(["--topic", "Topic", "--source", "notes"])
    assert exit_code == 1

    conn = db.connect()
    run_id = conn.execute("SELECT id FROM runs").fetchone()["id"]
    assert db.get_run(conn, run_id)["status"] == "error"

    # Second attempt: everything now succeeds. Re-stub so submit_job no
    # longer raises.
    _stub_all_stages(monkeypatch, driver)

    exit_code = driver.main(["--resume", run_id])

    assert exit_code == 0
    assert db.get_run(conn, run_id)["status"] == "done"


def test_resume_scene_left_at_submitted_only_polls(monkeypatch, driver):
    """A scene stuck at status == 'submitted' (crash after submit, before
    poll completed) must not be resubmitted as a duplicate job on resume —
    only polled."""
    _stub_all_stages(monkeypatch, driver)
    conn = db.connect()
    run_id = "existing-run"
    db.create_run(conn, run_id, "Topic", "tech-ai-news")
    db.add_source(conn, run_id, 0, "https://example.com/a")
    db.save_source_cleaned_text(conn, run_id, 0, "already cleaned")
    db.save_script_stage(conn, run_id, "polish", "already polished")
    db.save_scenes(
        conn, run_id,
        [{"index": 0, "narration_text": "Hi.", "visual_prompt": "a boat", "media_type": "video"}],
    )
    db.update_scene(conn, run_id, 0, job_id="job-orphan", status="submitted")
    db.update_run_status(conn, run_id, "generating")

    def fail_submit(*a, **kw):
        raise AssertionError("should not resubmit a job left 'submitted' by a prior crash")

    monkeypatch.setattr(driver.assets, "submit_job", fail_submit)
    monkeypatch.setattr(
        driver.assets, "poll_job",
        lambda base, job_id, **kw: {
            "status": "done",
            "result": {"host_paths": ["data/comfyui/ComfyUI/output/x.png"]},
        },
    )

    exit_code = driver.main(["--resume", run_id])

    assert exit_code == 0
    assert db.get_run(conn, run_id)["status"] == "done"
