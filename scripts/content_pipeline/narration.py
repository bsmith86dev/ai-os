"""Narration stage: synthesizes per-scene audio via the existing Kokoro
TTS service and measures its real duration — the authoritative length
used for assembly, never the storyboard's duration_hint_seconds."""
from __future__ import annotations

import json
import subprocess
from pathlib import Path

import requests

_TTS_TIMEOUT = 60


def probe_duration_seconds(path: Path) -> float:
    result = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "json", str(path)],
        capture_output=True, text=True, check=True,
    )
    data = json.loads(result.stdout)
    return float(data["format"]["duration"])


def synthesize_scene_audio(
    tts_base_url: str,
    text: str,
    output_path: Path,
    *,
    voice: str = "af_bella",
) -> float:
    response = requests.post(
        f"{tts_base_url}/v1/audio/speech",
        json={"input": text, "voice": voice},
        timeout=_TTS_TIMEOUT,
    )
    response.raise_for_status()
    Path(output_path).write_bytes(response.content)
    return probe_duration_seconds(output_path)
