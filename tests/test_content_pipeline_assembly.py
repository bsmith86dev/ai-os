"""Assembly stage: fit each scene's visual to its narration duration,
concat, mux audio, burn subtitles — all via faked subprocess calls."""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from content_pipeline import assembly  # noqa: E402


@pytest.fixture
def fake_run(monkeypatch):
    calls = []

    def _fake(cmd, capture_output, text):
        calls.append(cmd)
        # Real ffmpeg writes to its declared output path (always the last
        # cmd arg for every invocation in assembly.py); later steps (e.g.
        # os.replace()'ing the burn-subtitles temp file, or reading the
        # SRT) depend on that file actually existing, so write a dummy
        # file there too. ffmpeg's own encode is exactly what's faked.
        Path(cmd[-1]).write_bytes(b"fake-ffmpeg-output")
        return SimpleNamespace(returncode=0, stderr="")

    monkeypatch.setattr(assembly.subprocess, "run", _fake)
    return calls


def test_render_scene_visual_video_uses_stream_loop_and_scale_pad(fake_run, tmp_path):
    out = tmp_path / "scene_000.mp4"

    assembly.render_scene_visual("/src/clip.mp4", 8.0, out, is_video=True)

    cmd = fake_run[0]
    assert cmd[0] == "ffmpeg"
    assert "-stream_loop" in cmd
    assert "-t" in cmd and cmd[cmd.index("-t") + 1] == "8.000"
    assert "-an" in cmd
    assert any("scale=1280:720" in part for part in cmd)
    assert "-r" in cmd and cmd[cmd.index("-r") + 1] == str(assembly.TARGET_FPS)


def test_render_scene_visual_image_uses_loop_and_scale_pad(fake_run, tmp_path):
    out = tmp_path / "scene_001.mp4"

    assembly.render_scene_visual("/src/title.png", 3.0, out, is_video=False)

    cmd = fake_run[0]
    assert "-loop" in cmd and cmd[cmd.index("-loop") + 1] == "1"
    assert "-t" in cmd and cmd[cmd.index("-t") + 1] == "3.000"
    assert any("scale=1280:720" in part for part in cmd)
    assert "-r" in cmd and cmd[cmd.index("-r") + 1] == str(assembly.TARGET_FPS)


def test_run_raises_with_stderr_on_nonzero_exit(monkeypatch, tmp_path):
    monkeypatch.setattr(
        assembly.subprocess, "run",
        lambda cmd, capture_output, text: SimpleNamespace(returncode=1, stderr="boom"),
    )

    with pytest.raises(RuntimeError, match="boom"):
        assembly.render_scene_visual("/src/x.mp4", 1.0, tmp_path / "o.mp4", is_video=True)


def test_assemble_video_runs_all_steps_in_order(fake_run, tmp_path, monkeypatch):
    monkeypatch.setattr(assembly, "_sha256_of", lambda path: "deadbeef")
    scenes = [
        {
            "asset_path": "/src/scene0.mp4", "audio_path": str(tmp_path / "a0.wav"),
            "duration_seconds": 5.0, "media_type": "video",
            "segments": [{"start": 0.0, "end": 1.0, "text": "Hi."}],
        },
        {
            "asset_path": "/src/scene1.png", "audio_path": str(tmp_path / "a1.wav"),
            "duration_seconds": 3.0, "media_type": "image",
            "segments": [{"start": 0.0, "end": 1.0, "text": "Bye."}],
        },
    ]
    work_dir = tmp_path / "work"
    output_path = tmp_path / "final.mp4"

    assembly.assemble_video(scenes, work_dir, output_path)

    # 2 scene renders + concat visuals + concat audio + mux + burn subtitles
    assert len(fake_run) == 6
    assert fake_run[0][0] == "ffmpeg"  # scene 0 render
    assert fake_run[1][0] == "ffmpeg"  # scene 1 render
    assert "concat" in fake_run[2]     # visual concat
    assert "concat" in fake_run[3]     # audio concat
    assert fake_run[4][fake_run[4].index("-i") + 1].endswith("silent.mp4")  # mux
    assert any("subtitles=" in part for part in fake_run[5])  # burn subtitles

    srt_path = work_dir / "captions.srt"
    assert srt_path.exists()
    assert "Hi." in srt_path.read_text()
    assert "Bye." in srt_path.read_text()
    # scene 1's segment offset must be scene 0's duration (5.0s)
    assert "00:00:05,000" in srt_path.read_text()

    # Final file lands only at the advertised output path, not at the
    # work_dir temp path the subtitle burn-in actually renders to.
    assert output_path.exists()
    assert not (work_dir / "final.mp4").exists()


def test_assemble_video_leaves_no_file_at_output_path_on_burn_failure(tmp_path, monkeypatch):
    """If burn_subtitles fails mid-encode, ffmpeg may still leave a
    truncated file behind at whatever path it was pointed at (that's
    normal ffmpeg behavior on a killed/erroring encode) — assemble_video
    must point that risk at a work_dir temp path, never at output_path,
    so a failed run never leaves a corrupt file at the path the docs and
    operator treat as authoritative."""

    def _fake_but_fail_on_subtitles(cmd, capture_output, text):
        # Simulate real ffmpeg: it can write partial bytes to its declared
        # output path even on a failing run, before returning nonzero.
        Path(cmd[-1]).write_bytes(b"partial-ffmpeg-output")
        if any("subtitles=" in part for part in cmd):
            return SimpleNamespace(returncode=1, stderr="burn-in failed")
        return SimpleNamespace(returncode=0, stderr="")

    monkeypatch.setattr(assembly.subprocess, "run", _fake_but_fail_on_subtitles)

    scenes = [
        {
            "asset_path": "/src/scene0.mp4", "audio_path": str(tmp_path / "a0.wav"),
            "duration_seconds": 5.0, "media_type": "video",
            "segments": [{"start": 0.0, "end": 1.0, "text": "Hi."}],
        },
    ]
    work_dir = tmp_path / "work"
    output_path = tmp_path / "final.mp4"

    with pytest.raises(RuntimeError, match="burn-in failed"):
        assembly.assemble_video(scenes, work_dir, output_path)

    assert not output_path.exists()
    # The partial file, if it exists at all, is confined to the work dir.
    leftover = work_dir / "final.mp4"
    if leftover.exists():
        assert leftover != output_path
