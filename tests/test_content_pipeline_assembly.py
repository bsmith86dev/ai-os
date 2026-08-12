"""Assembly stage: fit each scene's visual to its narration duration,
concat, mux audio, burn subtitles — all via faked subprocess calls."""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from content_pipeline import assembly  # noqa: E402

_HAS_REAL_FFMPEG = shutil.which("ffmpeg") is not None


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


# --- Item 2 (was M10): subtitles= filtergraph path escaping -----------
#
# The original M10 fix looked plausible (single-level `\:` escaping, plus
# a bare quote-wrap for apostrophes) but a re-review proved it fails
# against the real ffmpeg binary with the byte-identical parse error as no
# escaping at all: an ffmpeg `-vf` value passes through TWO tokenizer
# layers (the filtergraph parser, then the individual filter's own
# option-value parser), each consuming one level of backslash escaping.
# The exact-string assertions below, and the real-ffmpeg subprocess tests
# further down, were both verified against the actual installed ffmpeg
# binary (4.4.2) before being written here -- see
# `.superpowers/sdd/followup-fix-report-2.md` for the literal commands run
# and their exit codes.

def test_burn_subtitles_escapes_colon_in_srt_path(fake_run, tmp_path):
    srt_path = tmp_path / "work:dir" / "captions.srt"
    srt_path.parent.mkdir(parents=True, exist_ok=True)
    out = tmp_path / "out.mp4"

    assembly.burn_subtitles(tmp_path / "in.mp4", srt_path, out)

    cmd = fake_run[0]
    vf_arg = cmd[cmd.index("-vf") + 1]
    assert vf_arg.startswith("subtitles=")
    assert vf_arg == f"subtitles={assembly._escape_subtitles_path(srt_path)}"
    # The raw (unescaped) colon inside the directory name must not appear
    # verbatim after "subtitles=" -- only the (doubled-backslash) escaped
    # form survives both tokenizer layers.
    bs = "\\"
    assert ("work" + bs * 2 + ":dir") in vf_arg


def test_escape_subtitles_path_matches_verified_expected_strings():
    """Exact-string regression coverage for the two-tokenizer-layer
    escaping scheme. `:` and `=` are special only to the inner
    option-value parser and need doubled backslashes to survive both
    layers, same as a literal `\\`; `'` is special to both layers and
    needs a third backslash beyond that (see
    `test_burn_subtitles_escaped_path_parses_under_real_ffmpeg` below);
    `,` `;` `[` `]` are special only to the outer filtergraph parser and
    need exactly one."""
    bs = "\\"
    assert assembly._escape_subtitles_path("/tmp/a:b.srt") == "/tmp/a" + bs * 2 + ":b.srt"
    assert assembly._escape_subtitles_path("/tmp/a=b.srt") == "/tmp/a" + bs * 2 + "=b.srt"
    assert assembly._escape_subtitles_path("/tmp/it's.srt") == "/tmp/it" + bs * 3 + "'s.srt"
    assert (
        assembly._escape_subtitles_path("/tmp/a:it's.srt")
        == "/tmp/a" + bs * 2 + ":it" + bs * 3 + "'s.srt"
    )
    assert (
        assembly._escape_subtitles_path("/tmp/a" + bs + "b.srt")
        == "/tmp/a" + bs * 4 + "b.srt"
    )
    assert assembly._escape_subtitles_path("/tmp/a,b;c[d]e.srt") == (
        "/tmp/a" + bs + ",b" + bs + ";c" + bs + "[d" + bs + "]e.srt"
    )
    assert assembly._escape_subtitles_path("/tmp/a=b:c'd,e.srt") == (
        "/tmp/a" + bs * 2 + "=b" + bs * 2 + ":c" + bs * 3 + "'d" + bs + ",e.srt"
    )


@pytest.mark.skipif(not _HAS_REAL_FFMPEG, reason="real ffmpeg binary not available on this host")
@pytest.mark.parametrize(
    "dirname",
    ["work:dir", "it's_dir", "wor:k's_dir", "a,b;c[d]e_dir", "k=v_dir", "a=b:c'd,e_dir"],
    ids=[
        "colon", "apostrophe", "colon_and_apostrophe", "comma_semicolon_brackets",
        "equals", "equals_colon_apostrophe_comma",
    ],
)
def test_burn_subtitles_escaped_path_parses_under_real_ffmpeg(tmp_path, dirname):
    """This is the test that would have caught the previous fix's
    failure: it shells out to the REAL ffmpeg binary (not a faked
    subprocess.run) with a minimal `color=black` source and a real,
    non-empty .srt file at a nasty path, and asserts rc==0 -- exactly what
    the re-reviewer did by hand to disprove the prior fix (see
    followup-fix-findings-2.md Item 2)."""
    srt_dir = tmp_path / dirname
    srt_dir.mkdir()
    srt_path = srt_dir / "captions.srt"
    srt_path.write_text("1\n00:00:00,000 --> 00:00:01,000\nHello\n\n")

    escaped = assembly._escape_subtitles_path(srt_path)
    out_png = tmp_path / "out.png"
    cmd = [
        "ffmpeg", "-y", "-f", "lavfi", "-i", "color=black:s=64x64:d=1",
        "-vf", f"subtitles={escaped}",
        "-frames:v", "1", str(out_png),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True)

    assert proc.returncode == 0, proc.stderr
    assert out_png.exists()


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
