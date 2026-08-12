"""Immutable quality-profile contracts for the content pipeline."""

from __future__ import annotations

from dataclasses import dataclass
from types import MappingProxyType
from typing import Mapping


@dataclass(frozen=True)
class QualityProfile:
    name: str
    narration_backend: str
    voice_profile_id: str
    image_workflow: str
    hero_video_preset: str
    prompt_contract_version: str
    canvas_width: int
    canvas_height: int
    hero_window_size: int


PROFILES: Mapping[str, QualityProfile] = MappingProxyType({
    "fast": QualityProfile(
        name="fast",
        narration_backend="kokoro",
        voice_profile_id="af_bella",
        image_workflow="sdxl_txt2img.json",
        hero_video_preset="fast",
        prompt_contract_version="legacy-v1",
        canvas_width=1280,
        canvas_height=720,
        hero_window_size=3,
    ),
    "polished": QualityProfile(
        name="polished",
        narration_backend="xtts-v2",
        voice_profile_id="self_natural",
        image_workflow="flux_cinematic_16x9.json",
        hero_video_preset="quality-i2v",
        prompt_contract_version="cinematic-photoreal-v1",
        canvas_width=1280,
        canvas_height=720,
        hero_window_size=3,
    ),
})


def get_profile(name: str) -> QualityProfile:
    """Return a registered profile or reject an unknown profile name."""
    try:
        return PROFILES[name]
    except KeyError as exc:
        raise ValueError(f"unknown quality profile: {name}") from exc
