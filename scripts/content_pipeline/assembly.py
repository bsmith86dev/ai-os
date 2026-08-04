"""Assembly stage: fits each scene's visual to its real narration
duration, concats scenes, mux narration audio, burns subtitles — all via
ffmpeg/ffprobe on the host."""
from __future__ import annotations

import hashlib
import os
import subprocess
from pathlib import Path

from .subtitles import build_srt

TARGET_WIDTH = 1280
TARGET_HEIGHT = 720
# Fixed output fps for every rendered scene clip. Image scenes default to
# ffmpeg's 25fps and video scenes inherit their source rate (job-worker
# presets produce 16fps/24fps) — without normalizing both to the same
# value, `_concat`'s `-c copy` stream-copy across mixed image/video scenes
# produces non-monotonic DTS and narration/subtitle drift.
TARGET_FPS = 30
_SCALE_PAD = (
    f"scale={TARGET_WIDTH}:{TARGET_HEIGHT}:force_original_aspect_ratio=decrease,"
    f"pad={TARGET_WIDTH}:{TARGET_HEIGHT}:(ow-iw)/2:(oh-ih)/2,setsar=1"
)


def _run(cmd: list[str]) -> None:
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(f"command failed: {' '.join(cmd)}\n{result.stderr[-2000:]}")


def _sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def render_scene_visual(source_path, duration_seconds: float, output_path, *, is_video: bool) -> None:
    if is_video:
        cmd = [
            "ffmpeg", "-y", "-stream_loop", "-1", "-i", str(source_path),
            "-t", f"{duration_seconds:.3f}",
            "-vf", _SCALE_PAD, "-an",
            "-r", str(TARGET_FPS),
            "-c:v", "libx264", "-pix_fmt", "yuv420p",
            str(output_path),
        ]
    else:
        cmd = [
            "ffmpeg", "-y", "-loop", "1", "-i", str(source_path),
            "-t", f"{duration_seconds:.3f}",
            "-vf", _SCALE_PAD,
            "-r", str(TARGET_FPS),
            "-c:v", "libx264", "-pix_fmt", "yuv420p",
            str(output_path),
        ]
    _run(cmd)


def _concat(paths: list, output_path: Path, work_dir: Path, list_name: str) -> None:
    filelist = Path(work_dir) / list_name
    filelist.write_text("".join(f"file '{Path(p).resolve()}'\n" for p in paths))
    _run(["ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", str(filelist), "-c", "copy", str(output_path)])


def mux_audio(video_path, audio_path, output_path) -> None:
    _run([
        "ffmpeg", "-y", "-i", str(video_path), "-i", str(audio_path),
        "-c:v", "copy", "-c:a", "aac", "-shortest", str(output_path),
    ])


def burn_subtitles(video_path, srt_path, output_path) -> None:
    _run([
        "ffmpeg", "-y", "-i", str(video_path),
        "-vf", f"subtitles={srt_path}",
        "-c:a", "copy", str(output_path),
    ])


def assemble_video(scenes: list[dict], work_dir, output_path) -> Path:
    """`scenes`: ordered list of dicts with asset_path, audio_path,
    duration_seconds, media_type, segments (scene-relative STT segments).
    Writes the final assembled+subtitled .mp4 to `output_path`.

    Subtitle burn-in renders into a temp path inside `work_dir` first and
    is only os.replace()'d onto `output_path` after it succeeds, so a
    failure mid-encode never leaves a truncated file at the path the
    operator is told to look at — only (at most) in the work dir."""
    work_dir = Path(work_dir)
    output_path = Path(output_path)
    work_dir.mkdir(parents=True, exist_ok=True)

    visual_clips = []
    for index, scene in enumerate(scenes):
        clip_path = work_dir / f"scene_{index:03d}.mp4"
        render_scene_visual(
            scene["asset_path"], scene["duration_seconds"], clip_path,
            is_video=(scene["media_type"] == "video"),
        )
        visual_clips.append(clip_path)

    silent_video = work_dir / "silent.mp4"
    _concat(visual_clips, silent_video, work_dir, "concat_visuals.txt")

    narration_track = work_dir / "narration.wav"
    _concat([s["audio_path"] for s in scenes], narration_track, work_dir, "concat_audio.txt")

    muxed = work_dir / "muxed.mp4"
    mux_audio(silent_video, narration_track, muxed)

    offset = 0.0
    scenes_with_segments = []
    for scene in scenes:
        scenes_with_segments.append((offset, scene["segments"]))
        offset += scene["duration_seconds"]
    srt_path = work_dir / "captions.srt"
    srt_path.write_text(build_srt(scenes_with_segments))

    tmp_output = work_dir / "final.mp4"
    burn_subtitles(muxed, srt_path, tmp_output)
    os.replace(tmp_output, output_path)
    return output_path
