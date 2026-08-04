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


def _escape_subtitles_path(path) -> str:
    """Escape a path for use as the `subtitles=` filter's filename value.

    An ffmpeg `-vf` value passes through TWO separate tokenizer layers --
    the filtergraph parser, then the individual filter's own option-value
    parser -- each of which consumes one level of backslash escaping. A
    single level of escaping (e.g. just `\\:` for a colon) gets fully
    consumed by the first layer, so the special character reaches the
    second layer unescaped and still breaks the parse. This is why an
    earlier version of this function (single-level `\\:` and a bare
    quote-wrap for `'`) looked plausible but actually failed identically
    to no escaping at all when run through the real ffmpeg binary.

    This version was verified against the real ffmpeg 4.4.2 binary (not
    just asserted against a hand-picked expected string) for paths
    containing: a colon, an equals sign, an apostrophe, all combinations
    of those, a comma, a semicolon, square brackets, and a literal
    backslash -- see `.superpowers/sdd/followup-fix-report-2.md` and the
    round-2 re-review for the literal commands and exit codes.

    The backslash count each character needs follows directly from which
    of the two tokenizer layers treats it as special:
    - `:` and `=` are special ONLY to the inner option-value parser (the
      `subtitles` filter's own `key=value` syntax) -- they need exactly
      two backslashes once both layers are accounted for: escape once
      below, then double every backslash for the second layer.
    - `,` `;` `[` `]` are special ONLY to the outer filtergraph parser --
      they need exactly one backslash, added after the doubling step so
      it isn't itself doubled.
    - `'` and `\\` itself are special to BOTH layers (a bare `'` is also
      the filtergraph's own quoting character) -- `\\` ends up doubled
      twice (four backslashes total, from the two `.replace("\\", ...)`
      calls below); `'` gets the same doubling plus one further backslash
      from the dedicated pass at the end of this function.
    """
    # Level 1: filter option-value escaping (subtitles/libass's own parser).
    escaped = (
        str(path)
        .replace("\\", "\\\\")
        .replace(":", "\\:")
        .replace("=", "\\=")
        .replace("'", "\\'")
    )
    # Level 2: filtergraph escaping on top of level 1 -- re-doubling every
    # backslash is what makes level 1's `:`/`'` escapes survive as
    # doubled-backslash sequences once the outer parser also unescapes.
    escaped = escaped.replace("\\", "\\\\")
    for reserved in (",", ";", "[", "]"):
        escaped = escaped.replace(reserved, "\\" + reserved)
    # `'` alone needs a third backslash beyond the doubling every other
    # escaped character gets (see docstring above).
    escaped = escaped.replace("\\\\'", "\\\\\\'")
    return escaped


def burn_subtitles(video_path, srt_path, output_path) -> None:
    escaped = _escape_subtitles_path(srt_path)
    _run([
        "ffmpeg", "-y", "-i", str(video_path),
        "-vf", f"subtitles={escaped}",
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
