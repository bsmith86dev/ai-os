"""Sequences the outline -> expand -> polish agent calls and persists
each stage's output."""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from content_pipeline import db, script_stages  # noqa: E402


def test_run_script_chain_calls_agents_in_order_and_persists_each_stage(tmp_path, monkeypatch):
    conn = db.connect(tmp_path / "pipeline.sqlite")
    db.create_run(conn, "run-1", "Pi-hole 6 Released", "tech-ai-news")

    calls = []
    captured_timeouts = []

    def fake_post(url, json, timeout):
        calls.append((url, json["input"]))
        captured_timeouts.append(timeout)
        name = url.rsplit("/", 2)[1]
        outputs = {
            "script-outline": "1. intro\n2. body",
            "script-expand": "Full draft prose.",
            "script-polish": "Polished final script.",
        }
        return SimpleNamespace(
            raise_for_status=lambda: None,
            json=lambda: {"output": outputs[name]},
        )

    monkeypatch.setattr(script_stages.requests, "post", fake_post)

    polished = script_stages.run_script_chain(
        "http://127.0.0.1:8001", conn, "run-1", "Pi-hole 6 Released", ["source text"],
    )

    assert polished == "Polished final script."
    assert [c[0] for c in calls] == [
        "http://127.0.0.1:8001/v1/agents/script-outline/run",
        "http://127.0.0.1:8001/v1/agents/script-expand/run",
        "http://127.0.0.1:8001/v1/agents/script-polish/run",
    ]
    assert "Pi-hole 6 Released" in calls[0][1]
    assert "source text" in calls[0][1]
    assert "1. intro" in calls[1][1]  # expand sees the outline
    assert calls[2][1] == "Full draft prose."  # polish sees only the draft
    assert captured_timeouts == [600, 600, 600]

    assert db.get_script_stage(conn, "run-1", "outline") == "1. intro\n2. body"
    assert db.get_script_stage(conn, "run-1", "expand") == "Full draft prose."
    assert db.get_script_stage(conn, "run-1", "polish") == "Polished final script."


def test_run_script_chain_raises_on_empty_agent_output(tmp_path, monkeypatch):
    conn = db.connect(tmp_path / "pipeline.sqlite")
    db.create_run(conn, "run-1", "Topic", "tech-ai-news")

    monkeypatch.setattr(
        script_stages.requests, "post",
        lambda url, json, timeout: SimpleNamespace(
            raise_for_status=lambda: None, json=lambda: {"output": "   "},
        ),
    )

    with pytest.raises(ValueError, match="empty output"):
        script_stages.run_script_chain("http://127.0.0.1:8001", conn, "run-1", "Topic", [])
