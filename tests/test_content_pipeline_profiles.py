"""Contract tests for the opt-in content quality profile registry."""

from __future__ import annotations

import sys
from dataclasses import FrozenInstanceError
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from content_pipeline import profiles  # noqa: E402


def test_fast_is_the_default_compatibility_profile():
    profile = profiles.get_profile("fast")

    assert profile.narration_backend == "kokoro"
    assert profile.image_workflow == "sdxl_txt2img.json"
    assert profile.hero_video_preset == "fast"


def test_polished_resolves_replaceable_backends():
    profile = profiles.get_profile("polished")

    assert profile.narration_backend == "xtts-v2"
    assert profile.voice_profile_id == "self_natural"
    assert profile.image_workflow == "flux_cinematic_16x9.json"
    assert profile.hero_video_preset == "quality-i2v"
    assert profile.prompt_contract_version == "cinematic-photoreal-v1"
    assert (profile.canvas_width, profile.canvas_height) == (1280, 720)


def test_unknown_profile_fails_closed():
    with pytest.raises(ValueError, match="unknown quality profile"):
        profiles.get_profile("future-model")


def test_registry_records_are_immutable():
    with pytest.raises(FrozenInstanceError):
        profiles.PROFILES["fast"].canvas_width = 1
