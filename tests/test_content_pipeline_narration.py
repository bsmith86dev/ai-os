"""Narration stage: synthesize per-scene audio via Kokoro TTS and
measure its real duration."""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from content_pipeline import narration  # noqa: E402


def test_probe_duration_seconds_parses_ffprobe_output(monkeypatch):
    def fake_run(cmd, capture_output, text, check):
        assert cmd[0] == "ffprobe"
        return SimpleNamespace(stdout='{"format": {"duration": "3.375000"}}', returncode=0)

    monkeypatch.setattr(narration.subprocess, "run", fake_run)

    duration = narration.probe_duration_seconds(Path("/tmp/clip.wav"))

    assert duration == pytest.approx(3.375)


def test_synthesize_scene_audio_writes_file_and_returns_duration(tmp_path, monkeypatch):
    captured = {}

    def fake_post(url, json, timeout):
        captured["url"] = url
        captured["json"] = json
        return SimpleNamespace(raise_for_status=lambda: None, content=b"RIFF....WAVEfmt ")

    monkeypatch.setattr(narration.requests, "post", fake_post)
    monkeypatch.setattr(narration, "probe_duration_seconds", lambda path: 4.2)

    output_path = tmp_path / "scene_000_narration.wav"
    duration = narration.synthesize_scene_audio("http://127.0.0.1:8004", "Hello world.", output_path)

    assert captured["url"] == "http://127.0.0.1:8004/v1/audio/speech"
    assert captured["json"] == {"input": "Hello world.", "voice": "af_bella"}
    assert output_path.read_bytes() == b"RIFF....WAVEfmt "
    assert duration == 4.2


def test_synthesize_scene_audio_honors_custom_voice(tmp_path, monkeypatch):
    captured = {}
    monkeypatch.setattr(
        narration.requests, "post",
        lambda url, json, timeout: (captured.update(json=json) or SimpleNamespace(
            raise_for_status=lambda: None, content=b"x",
        )),
    )
    monkeypatch.setattr(narration, "probe_duration_seconds", lambda path: 1.0)

    narration.synthesize_scene_audio(
        "http://127.0.0.1:8004", "Hi.", tmp_path / "a.wav", voice="am_michael",
    )

    assert captured["json"]["voice"] == "am_michael"
