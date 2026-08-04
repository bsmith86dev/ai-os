"""Subtitles stage: transcribes each scene's narration audio (via the
existing STT service's verbose_json format, Task 1) and builds one
run-level SRT with correct absolute offsets across scenes."""
from __future__ import annotations

from pathlib import Path

import requests

_STT_TIMEOUT = 60


def transcribe_scene(stt_base_url: str, audio_path: Path) -> list[dict]:
    with open(audio_path, "rb") as handle:
        response = requests.post(
            f"{stt_base_url}/v1/audio/transcriptions",
            files={"file": (Path(audio_path).name, handle, "audio/wav")},
            data={"response_format": "verbose_json"},
            timeout=_STT_TIMEOUT,
        )
    response.raise_for_status()
    return response.json()["segments"]


def _format_srt_timestamp(seconds: float) -> str:
    millis_total = round(seconds * 1000)
    hours, millis_total = divmod(millis_total, 3_600_000)
    minutes, millis_total = divmod(millis_total, 60_000)
    secs, millis = divmod(millis_total, 1000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d},{millis:03d}"


def build_srt(scenes_with_segments: list[tuple[float, list[dict]]]) -> str:
    """`scenes_with_segments`: [(scene_offset_seconds, segments), ...] in
    scene order. Segment start/end are scene-relative; this adds each
    scene's cumulative offset to produce one continuous timeline."""
    blocks = []
    index = 1
    for offset, segments in scenes_with_segments:
        for segment in segments:
            start = offset + segment["start"]
            end = offset + segment["end"]
            blocks.append(
                f"{index}\n{_format_srt_timestamp(start)} --> {_format_srt_timestamp(end)}\n"
                f"{segment['text'].strip()}\n"
            )
            index += 1
    return "\n".join(blocks)
