"""Storyboard stage: calls the storyboard agent and validates its raw
text output against the Scene contract before anything downstream
trusts it."""
from __future__ import annotations

import json

import requests

_TIMEOUT = 180
_REQUIRED_SCENE_KEYS = {"index", "narration_text", "visual_prompt", "media_type", "duration_hint_seconds"}
_VALID_MEDIA_TYPES = {"image", "video"}


def parse_storyboard(raw_output: str) -> list[dict]:
    try:
        data = json.loads(raw_output)
    except json.JSONDecodeError as exc:
        raise ValueError(
            f"storyboard agent did not return valid JSON: {exc}\nraw output: {raw_output[:500]}"
        ) from exc

    scenes = data.get("scenes") if isinstance(data, dict) else None
    if not isinstance(scenes, list) or not scenes:
        raise ValueError(f"storyboard JSON has no scenes list: {raw_output[:500]}")

    validated = []
    for expected_index, scene in enumerate(scenes):
        if not isinstance(scene, dict):
            raise ValueError(f"scene {expected_index} is not an object: {scene!r}")
        missing = _REQUIRED_SCENE_KEYS - scene.keys()
        if missing:
            raise ValueError(f"scene {expected_index} missing keys {missing}: {scene}")
        if scene["media_type"] not in _VALID_MEDIA_TYPES:
            raise ValueError(f"scene {expected_index} has invalid media_type: {scene['media_type']!r}")
        if type(scene["index"]) is not int:
            raise ValueError(f"scene {expected_index} has non-integer index: {scene['index']!r} ({type(scene['index']).__name__})")
        if scene["index"] != expected_index:
            raise ValueError(f"scene {expected_index} has out-of-order index {scene['index']}")
        validated.append({key: scene[key] for key in _REQUIRED_SCENE_KEYS})
    return validated


def generate_storyboard(orchestrator_base_url: str, script_text: str) -> list[dict]:
    response = requests.post(
        f"{orchestrator_base_url}/v1/agents/storyboard/run",
        json={"input": script_text},
        timeout=_TIMEOUT,
    )
    response.raise_for_status()
    raw_output = response.json()["output"]
    return parse_storyboard(raw_output)
