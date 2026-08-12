"""services/stt/app.py verbose_json response format."""

from __future__ import annotations

import importlib.util
import sys
import types
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

REPO_ROOT = Path(__file__).resolve().parents[1]


class _FakeSegment:
    def __init__(self, start, end, text):
        self.start = start
        self.end = end
        self.text = text


class _FakeInfo:
    language = "en"
    language_probability = 0.99
    duration = 3.5


class _FakeModel:
    def transcribe(self, path, **kwargs):
        segments = [
            _FakeSegment(0.0, 1.5, "Hello there."),
            _FakeSegment(1.5, 3.5, "This is a test."),
        ]
        return iter(segments), _FakeInfo()


@pytest.fixture
def stt_app(monkeypatch):
    fake_faster_whisper = types.ModuleType("faster_whisper")

    class _UnusedWhisperModel:
        def __init__(self, *a, **kw):
            raise AssertionError("real WhisperModel must never be constructed in tests")

    fake_faster_whisper.WhisperModel = _UnusedWhisperModel
    monkeypatch.setitem(sys.modules, "faster_whisper", fake_faster_whisper)

    spec = importlib.util.spec_from_file_location(
        "aios_test_stt_app", REPO_ROOT / "services" / "stt" / "app.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setattr(module, "_model", _FakeModel())
    return module


def test_verbose_json_includes_segment_timestamps(stt_app, tmp_path):
    client = TestClient(stt_app.app)
    audio = tmp_path / "clip.wav"
    audio.write_bytes(b"fake-wav-bytes")

    with audio.open("rb") as f:
        response = client.post(
            "/v1/audio/transcriptions",
            files={"file": ("clip.wav", f, "audio/wav")},
            data={"response_format": "verbose_json"},
        )

    assert response.status_code == 200
    body = response.json()
    assert body["text"] == "Hello there. This is a test."
    assert body["segments"] == [
        {"start": 0.0, "end": 1.5, "text": "Hello there."},
        {"start": 1.5, "end": 3.5, "text": "This is a test."},
    ]


def test_default_json_format_has_no_segments_key(stt_app, tmp_path):
    client = TestClient(stt_app.app)
    audio = tmp_path / "clip.wav"
    audio.write_bytes(b"fake-wav-bytes")

    with audio.open("rb") as f:
        response = client.post(
            "/v1/audio/transcriptions",
            files={"file": ("clip.wav", f, "audio/wav")},
        )

    assert response.status_code == 200
    assert "segments" not in response.json()


def test_text_format_still_returns_plain_string(stt_app, tmp_path):
    client = TestClient(stt_app.app)
    audio = tmp_path / "clip.wav"
    audio.write_bytes(b"fake-wav-bytes")

    with audio.open("rb") as f:
        response = client.post(
            "/v1/audio/transcriptions",
            files={"file": ("clip.wav", f, "audio/wav")},
            data={"response_format": "text"},
        )

    assert response.status_code == 200
    assert response.text.strip('"') == "Hello there. This is a test."
