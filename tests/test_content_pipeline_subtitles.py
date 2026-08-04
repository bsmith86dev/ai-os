"""Subtitles stage: transcribe narration audio and build a run-level SRT
with correct absolute offsets."""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from content_pipeline import subtitles  # noqa: E402


def test_transcribe_scene_requests_verbose_json_and_returns_segments(tmp_path, monkeypatch):
    audio = tmp_path / "scene_000.wav"
    audio.write_bytes(b"fake-wav")
    captured = {}

    def fake_post(url, files, data, timeout):
        captured["url"] = url
        captured["data"] = data
        captured["filename"] = files["file"][0]
        return SimpleNamespace(
            raise_for_status=lambda: None,
            json=lambda: {"segments": [{"start": 0.0, "end": 1.2, "text": "Hello."}]},
        )

    monkeypatch.setattr(subtitles.requests, "post", fake_post)

    segments = subtitles.transcribe_scene("http://127.0.0.1:8003", audio)

    assert captured["url"] == "http://127.0.0.1:8003/v1/audio/transcriptions"
    assert captured["data"] == {"response_format": "verbose_json"}
    assert captured["filename"] == "scene_000.wav"
    assert segments == [{"start": 0.0, "end": 1.2, "text": "Hello."}]


def test_format_srt_timestamp():
    assert subtitles._format_srt_timestamp(0.0) == "00:00:00,000"
    assert subtitles._format_srt_timestamp(1.5) == "00:00:01,500"
    assert subtitles._format_srt_timestamp(65.125) == "00:01:05,125"
    assert subtitles._format_srt_timestamp(3661.001) == "01:01:01,001"


def test_build_srt_applies_cumulative_offsets_and_sequential_index():
    scenes_with_segments = [
        (0.0, [{"start": 0.0, "end": 1.0, "text": "Scene one line one."}]),
        (5.0, [
            {"start": 0.0, "end": 0.8, "text": "Scene two line one."},
            {"start": 0.8, "end": 2.0, "text": "Scene two line two."},
        ]),
    ]

    srt = subtitles.build_srt(scenes_with_segments)

    assert srt == (
        "1\n00:00:00,000 --> 00:00:01,000\nScene one line one.\n\n"
        "2\n00:00:05,000 --> 00:00:05,800\nScene two line one.\n\n"
        "3\n00:00:05,800 --> 00:00:07,000\nScene two line two.\n"
    )


def test_build_srt_empty_scenes_produces_empty_string():
    assert subtitles.build_srt([]) == ""
