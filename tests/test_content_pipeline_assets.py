"""Asset generation stage: submit a scene to the existing job queue and
poll it to a terminal state."""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from content_pipeline import assets  # noqa: E402


def test_submit_job_posts_image_workflow(monkeypatch):
    posted = {}

    def fake_post(url, json, timeout):
        posted["url"] = url
        posted["json"] = json
        return SimpleNamespace(raise_for_status=lambda: None, json=lambda: {"job_id": "job-1"})

    monkeypatch.setattr(assets.requests, "post", fake_post)

    job_id = assets.submit_job(
        "http://127.0.0.1:8001", "image", "a red boat at sunset",
        image_workflow="sdxl_txt2img.json", video_preset="fast",
    )

    assert posted["url"] == "http://127.0.0.1:8001/v1/generate"
    assert posted["json"]["type"] == "image"
    assert posted["json"]["workflow"] == "sdxl_txt2img.json"
    assert "preset" not in posted["json"]
    assert job_id == "job-1"


def test_submit_job_posts_video_preset(monkeypatch):
    posted = {}
    monkeypatch.setattr(
        assets.requests, "post",
        lambda url, json, timeout: (posted.update(json=json) or SimpleNamespace(
            raise_for_status=lambda: None, json=lambda: {"job_id": "job-2"},
        )),
    )

    job_id = assets.submit_job(
        "http://127.0.0.1:8001", "video", "a red boat at sunset",
        image_workflow="sdxl_txt2img.json", video_preset="fast",
    )

    assert posted["json"]["type"] == "video"
    assert posted["json"]["preset"] == "fast"
    assert "workflow" not in posted["json"]
    assert job_id == "job-2"


def test_poll_job_returns_terminal_status_and_stops_polling(monkeypatch):
    statuses = iter(["queued", "running", "done"])
    poll_calls = []

    def fake_get(url, timeout):
        poll_calls.append(url)
        return SimpleNamespace(
            raise_for_status=lambda: None,
            json=lambda: {"job_id": "job-3", "status": next(statuses), "result": {"host_paths": ["p.png"]}},
        )

    monkeypatch.setattr(assets.requests, "get", fake_get)
    monkeypatch.setattr(assets.time, "sleep", lambda _seconds: None)

    job = assets.poll_job("http://127.0.0.1:8001", "job-3", poll_interval=0)

    assert job["status"] == "done"
    assert len(poll_calls) == 3


def test_poll_job_raises_timeout_error(monkeypatch):
    monkeypatch.setattr(
        assets.requests, "get",
        lambda url, timeout: SimpleNamespace(raise_for_status=lambda: None, json=lambda: {"job_id": "job-5", "status": "running"}),
    )
    clock = iter([0.0, 0.0, 100.0])
    monkeypatch.setattr(assets.time, "monotonic", lambda: next(clock))
    monkeypatch.setattr(assets.time, "sleep", lambda _seconds: None)

    with pytest.raises(TimeoutError):
        assets.poll_job("http://127.0.0.1:8001", "job-5", poll_interval=0, timeout_seconds=10)
