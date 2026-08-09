"""Storyboard stage: call the agent, parse and validate its JSON output."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from content_pipeline import storyboard  # noqa: E402

_VALID_SCENES = {
    "scenes": [
        {"index": 0, "narration_text": "Hello.", "visual_prompt": "a boat", "media_type": "video", "duration_hint_seconds": 5.0},
        {"index": 1, "narration_text": "World.", "visual_prompt": "title card", "media_type": "image", "duration_hint_seconds": 3.0},
    ]
}


def test_parse_storyboard_returns_scenes_for_valid_json():
    scenes = storyboard.parse_storyboard(json.dumps(_VALID_SCENES))

    assert len(scenes) == 2
    assert scenes[0]["media_type"] == "video"
    assert scenes[1]["media_type"] == "image"


def test_parse_storyboard_rejects_invalid_json():
    with pytest.raises(ValueError, match="valid JSON"):
        storyboard.parse_storyboard("not json at all")


def test_parse_storyboard_rejects_missing_scenes_key():
    with pytest.raises(ValueError, match="no scenes list"):
        storyboard.parse_storyboard(json.dumps({"foo": "bar"}))


def test_parse_storyboard_rejects_empty_scenes_list():
    with pytest.raises(ValueError, match="no scenes list"):
        storyboard.parse_storyboard(json.dumps({"scenes": []}))


def test_parse_storyboard_rejects_missing_keys():
    bad = {"scenes": [{"index": 0, "narration_text": "Hi", "media_type": "video"}]}
    with pytest.raises(ValueError, match="missing keys"):
        storyboard.parse_storyboard(json.dumps(bad))


def test_parse_storyboard_rejects_invalid_media_type():
    bad = json.loads(json.dumps(_VALID_SCENES))
    bad["scenes"][0]["media_type"] = "audio"
    with pytest.raises(ValueError, match="invalid media_type"):
        storyboard.parse_storyboard(json.dumps(bad))


def test_parse_storyboard_rejects_out_of_order_index():
    bad = json.loads(json.dumps(_VALID_SCENES))
    bad["scenes"][1]["index"] = 5
    with pytest.raises(ValueError, match="out-of-order index"):
        storyboard.parse_storyboard(json.dumps(bad))


def test_parse_storyboard_rejects_boolean_index():
    bad = json.loads(json.dumps(_VALID_SCENES))
    bad["scenes"][0]["index"] = True
    with pytest.raises(ValueError, match="non-integer index"):
        storyboard.parse_storyboard(json.dumps(bad))


def test_parse_storyboard_strips_extra_keys():
    extra = json.loads(json.dumps(_VALID_SCENES))
    extra["scenes"][0]["unexpected_field"] = "whatever"
    extra["scenes"][0]["another_extra"] = 42
    scenes = storyboard.parse_storyboard(json.dumps(extra))

    assert len(scenes) == 2
    assert set(scenes[0].keys()) == storyboard._REQUIRED_SCENE_KEYS
    assert "unexpected_field" not in scenes[0]
    assert "another_extra" not in scenes[0]


def test_generate_storyboard_posts_script_and_parses_response(monkeypatch):
    captured = {}

    def fake_post(url, json, timeout):
        captured["url"] = url
        captured["input"] = json["input"]
        captured["timeout"] = timeout
        return SimpleNamespace(
            raise_for_status=lambda: None,
            json=lambda: {"output": __import__("json").dumps(_VALID_SCENES)},
        )

    monkeypatch.setattr(storyboard.requests, "post", fake_post)

    scenes = storyboard.generate_storyboard("http://127.0.0.1:8001", "final script text")

    assert captured["url"] == "http://127.0.0.1:8001/v1/agents/storyboard/run"
    assert captured["input"] == "final script text"
    assert captured["timeout"] == 600
    assert len(scenes) == 2
