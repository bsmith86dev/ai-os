"""Cancellable, fail-closed video watermarking and provenance publication."""

from __future__ import annotations

import asyncio
import fcntl
import hashlib
import inspect
import json
import math
import os
import shutil
import signal
import stat
import tempfile
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

MANIFEST_LABEL = "ai-os.local.video"
WATERMARK_TEXT = "AI-generated | ai-os"
RAW_VIDEO_DIR = Path(os.getenv("RAW_VIDEO_DIR", "/raw-video"))
VERIFIED_VIDEO_DIR = Path(os.getenv("VERIFIED_VIDEO_DIR", "/verified-video"))
C2PA_PRIVATE_KEY_PATH = os.getenv("C2PA_PRIVATE_KEY_PATH", "/run/secrets/c2pa/private-key.pem")
C2PA_CERTIFICATE_PATH = os.getenv("C2PA_CERTIFICATE_PATH", "/run/secrets/c2pa/certificate.pem")
# c2patool's trust model requires the signing cert to chain to a separate
# trust anchor — a self-signed leaf cannot verify against itself. This is
# the root CA certificate scripts/init-c2pa issues the signing cert from.
C2PA_TRUST_ANCHOR_PATH = os.getenv("C2PA_TRUST_ANCHOR_PATH", "/run/secrets/c2pa/root-certificate.pem")


class VideoProvenanceError(RuntimeError):
    pass


class VideoProvenanceAborted(VideoProvenanceError):
    is_abort = True


def _uuid4(value: str) -> str:
    try:
        parsed = uuid.UUID(value)
    except (ValueError, TypeError, AttributeError) as exc:
        raise VideoProvenanceError("video job id must be a canonical UUID4") from exc
    if parsed.version != 4 or str(parsed) != value:
        raise VideoProvenanceError("video job id must be a canonical UUID4")
    return value


def _root(value, label):
    try:
        path = Path(value).resolve(strict=True)
    except OSError as exc:
        raise VideoProvenanceError(f"{label} is unavailable") from exc
    if not path.is_dir():
        raise VideoProvenanceError(f"{label} is not a directory")
    return path


def _source(value, root):
    path = Path(value)
    if path.is_symlink():
        raise VideoProvenanceError("video source escapes the raw staging root")
    try:
        resolved = path.resolve(strict=True)
        resolved.relative_to(root)
    except (OSError, ValueError) as exc:
        raise VideoProvenanceError("video source escapes the raw staging root") from exc
    if not resolved.is_file() or resolved.suffix.lower() != ".mp4" or resolved.stat().st_size <= 0:
        raise VideoProvenanceError("video source must be a non-empty regular MP4")
    return resolved


async def _is_aborted(abort) -> bool:
    if abort is None:
        return False
    if hasattr(abort, "is_set"):
        return bool(abort.is_set())
    value = abort()
    if inspect.isawaitable(value):
        value = await value
    return bool(value)


async def _terminate(process):
    try:
        os.killpg(process.pid, signal.SIGTERM)
    except ProcessLookupError:
        pass
    try:
        await asyncio.wait_for(process.wait(), timeout=2)
        return
    except asyncio.TimeoutError:
        pass
    try:
        os.killpg(process.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    await process.wait()


async def _run_tool(command, *, runner, deadline, abort, failure, env=None):
    if await _is_aborted(abort):
        raise VideoProvenanceAborted("video provenance processing aborted")
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise VideoProvenanceAborted("video provenance processing timed out")
    if runner is not None:
        try:
            result = runner(command, timeout=remaining, env=env)
            if inspect.isawaitable(result):
                task = asyncio.create_task(result)
                while not task.done():
                    if await _is_aborted(abort) or time.monotonic() >= deadline:
                        task.cancel()
                        await asyncio.gather(task, return_exceptions=True)
                        raise VideoProvenanceAborted(
                            "video provenance processing aborted"
                        )
                    await asyncio.sleep(0.05)
                result = await task
        except asyncio.TimeoutError as exc:
            raise VideoProvenanceAborted("video provenance processing timed out") from exc
        except VideoProvenanceAborted:
            raise
        except Exception as exc:
            raise VideoProvenanceError(failure) from exc
        if getattr(result, "returncode", None) != 0:
            raise VideoProvenanceError(failure)
        if await _is_aborted(abort):
            raise VideoProvenanceAborted("video provenance processing aborted")
        return result

    try:
        process = await asyncio.create_subprocess_exec(
            *command,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            start_new_session=True,
            env={**os.environ, **env} if env else None,
        )
    except Exception as exc:
        raise VideoProvenanceError(failure) from exc
    communicate = asyncio.create_task(process.communicate())
    try:
        while not communicate.done():
            if await _is_aborted(abort) or time.monotonic() >= deadline:
                await _terminate(process)
                await communicate
                raise VideoProvenanceAborted("video provenance processing aborted")
            await asyncio.sleep(min(0.1, max(0.01, deadline - time.monotonic())))
        stdout, _stderr = await communicate
    except asyncio.CancelledError:
        await _terminate(process)
        communicate.cancel()
        await asyncio.gather(communicate, return_exceptions=True)
        raise
    if process.returncode != 0:
        raise VideoProvenanceError(failure)
    return type("ToolResult", (), {"returncode": 0, "stdout": stdout.decode("utf-8", "replace")})()


def _probe(stdout, *, expected, require_h264):
    try:
        report = json.loads(stdout)
        fmt = report["format"]
        streams = [s for s in report["streams"] if s.get("codec_type") == "video"]
        stream = streams[0] if len(streams) == 1 else None
        fps_num, fps_den = stream["avg_frame_rate"].split("/", 1)
        values = {
            "width": int(stream["width"]),
            "height": int(stream["height"]),
            "fps": float(fps_num) / float(fps_den),
            "frames": int(stream["nb_frames"]),
            "duration": float(fmt["duration"]),
        }
    except (KeyError, TypeError, ValueError, IndexError, ZeroDivisionError, json.JSONDecodeError) as exc:
        raise VideoProvenanceError("video metadata report is malformed") from exc
    if "mp4" not in str(fmt.get("format_name", "")).lower():
        raise VideoProvenanceError("video container validation failed")
    if require_h264 and stream.get("codec_name") != "h264":
        raise VideoProvenanceError("final video codec validation failed")
    tolerance = 1.0 / expected["fps"]
    if (
        values["width"] != expected["width"]
        or values["height"] != expected["height"]
        or not math.isclose(values["fps"], expected["fps"], rel_tol=0, abs_tol=1e-6)
        or abs(values["frames"] - expected["frames"]) > 1
        or abs(values["duration"] - expected["frames"] / expected["fps"]) > tolerance
    ):
        raise VideoProvenanceError("video metadata does not match the job")
    return values


def _manifest(facts, *, prompt, preset, model, workflow, seed, key, cert, claim_label):
    data = {"prompt": prompt, "preset": preset, "model": model, "workflow": workflow,
            "seed": seed, "width": facts["width"], "height": facts["height"],
            "frames": facts["frames"], "fps": facts["fps"]}
    return {
        "label": claim_label, "claim_generator": "ai-os/1.0", "title": "ai-os generated video",
        "format": "video/mp4", "alg": "es256", "private_key": str(key), "sign_cert": str(cert),
        "assertions": [
            {"label": "c2pa.actions", "data": {"actions": [{"action": "c2pa.created", "digitalSourceType": "http://cv.iptc.org/newscodes/digitalsourcetype/trainedAlgorithmicMedia"}]}},
            {"label": "ai-os.video", "data": data},
        ],
    }


def _verify_report(stdout, expected_data, claim_label):
    try:
        report = json.loads(stdout)
        manifest = report["manifests"][claim_label]
        data = manifest["assertion_store"]["ai-os.video"]
    except (TypeError, KeyError, json.JSONDecodeError) as exc:
        raise VideoProvenanceError("C2PA verification report is malformed") from exc
    if report.get("validation_state") != "Valid" or report.get("active_manifest") != claim_label:
        raise VideoProvenanceError("C2PA verification failed")
    if data != expected_data:
        raise VideoProvenanceError("C2PA verification facts do not match the job")


def _sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write_event(event):
    path = Path(os.getenv("MEMORY_EVENTS_PATH", "/memory/events.jsonl"))
    path.parent.mkdir(parents=True, exist_ok=True)
    sanitized = {k: str(v) if isinstance(v, Path) else v for k, v in event.items()}
    with path.open("a", encoding="utf-8") as handle:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
        handle.write(json.dumps(sanitized, separators=(",", ":")) + "\n")
        handle.flush()
        os.fsync(handle.fileno())
        fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


async def process_video(*, source_path, job_id, prompt, preset, model, workflow, seed,
                        width, height, frames, fps, prompt_id=None, raw_root=RAW_VIDEO_DIR,
                        verified_root=VERIFIED_VIDEO_DIR, key_path=C2PA_PRIVATE_KEY_PATH,
                        certificate_path=C2PA_CERTIFICATE_PATH,
                        trust_anchor_path=C2PA_TRUST_ANCHOR_PATH, runner=None,
                        event_writer=_write_event, abort=None, timeout_seconds=2100):
    job_id = _uuid4(job_id)
    raw = _root(raw_root, "raw staging root")
    verified = _root(verified_root, "verified video root")
    if raw == verified:
        raise VideoProvenanceError("raw and verified video roots must be separate")
    source = _source(source_path, raw)
    key, cert = Path(key_path), Path(certificate_path)
    trust_anchor = Path(trust_anchor_path)
    if key.is_symlink() or not key.is_file() or stat.S_IMODE(key.stat().st_mode) & 0o077:
        raise VideoProvenanceError("C2PA signing identity is unavailable or insecure")
    if cert.is_symlink() or not cert.is_file():
        raise VideoProvenanceError("C2PA signing identity is unavailable or insecure")
    if trust_anchor.is_symlink() or not trust_anchor.is_file():
        raise VideoProvenanceError("C2PA signing identity is unavailable or insecure")
    final = verified / f"aios_video_{job_id}.mp4"
    if final.exists() or final.is_symlink():
        raise VideoProvenanceError("canonical verified video already exists")
    temp = Path(tempfile.mkdtemp(prefix=".video-", dir=verified))
    temp.chmod(0o700)
    watermarked, partial, manifest_path = temp / "watermarked.mp4", temp / "signed.partial.mp4", temp / "manifest.json"
    deadline = time.monotonic() + timeout_seconds
    expected = {"width": width, "height": height, "fps": fps, "frames": frames}
    try:
        probe = ["ffprobe", "-v", "error", "-show_streams", "-show_format", "-of", "json", str(source)]
        raw_report = await _run_tool(probe, runner=runner, deadline=deadline, abort=abort, failure="raw video validation failed")
        facts = _probe(raw_report.stdout, expected=expected, require_h264=False)
        draw = "drawtext=fontfile=/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf:text='AI-generated | ai-os':fontcolor=white:fontsize=24:box=1:boxcolor=black@0.55:boxborderw=8:x=w-tw-24:y=h-th-24"
        await _run_tool(["ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-i", str(source), "-vf", draw, "-c:v", "libx264", "-preset", "medium", "-crf", "20", "-pix_fmt", "yuv420p", "-movflags", "+faststart", "-f", "mp4", str(watermarked)], runner=runner, deadline=deadline, abort=abort, failure="FFmpeg video watermarking failed")
        claim_label = f"urn:c2pa:{uuid.uuid4()}"
        manifest = _manifest(facts, prompt=prompt, preset=preset, model=model, workflow=workflow, seed=seed, key=key, cert=cert, claim_label=claim_label)
        manifest_path.write_text(json.dumps(manifest, separators=(",", ":")), encoding="utf-8")
        await _run_tool(["c2patool", str(watermarked), "-m", str(manifest_path), "-o", str(partial)], runner=runner, deadline=deadline, abort=abort, failure="C2PA video signing failed")
        if not partial.is_file() or partial.stat().st_size <= 0:
            raise VideoProvenanceError("C2PA signing produced no video")
        trust_env = {"C2PATOOL_TRUST_ANCHORS": str(trust_anchor), "C2PATOOL_ALLOWED_LIST": str(trust_anchor)}
        verification = await _run_tool(["c2patool", str(partial), "--detailed"], runner=runner, deadline=deadline, abort=abort, failure="C2PA video verification failed", env=trust_env)
        _verify_report(verification.stdout, manifest["assertions"][1]["data"], claim_label)
        signed_report = await _run_tool(["ffprobe", "-v", "error", "-show_streams", "-show_format", "-of", "json", str(partial)], runner=runner, deadline=deadline, abort=abort, failure="signed video validation failed")
        _probe(
            signed_report.stdout,
            expected={
                "width": facts["width"],
                "height": facts["height"],
                "fps": facts["fps"],
                "frames": facts["frames"],
            },
            require_h264=True,
        )
        digest = _sha256(partial)
        if await _is_aborted(abort):
            raise VideoProvenanceAborted("video provenance processing aborted")
        event = {"event_type": "generation", "timestamp": datetime.now(timezone.utc).isoformat(), "data": {"kind": "video", "model": model, "input_prompt": prompt, "output_file": str(final), "output_hash": digest, "seed": seed, "workflow": workflow, "preset": preset, "prompt_id": prompt_id, "width": facts["width"], "height": facts["height"], "frames": facts["frames"], "fps": facts["fps"], "verification": {"embedded": True, "verified": True, "manifest_label": MANIFEST_LABEL}}}
        try:
            event_result = event_writer(event)
            if inspect.isawaitable(event_result):
                await event_result
        except Exception as exc:
            raise VideoProvenanceError("video provenance event write failed") from exc
        if await _is_aborted(abort):
            raise VideoProvenanceAborted("video provenance processing aborted")
        with partial.open("rb") as handle:
            os.fsync(handle.fileno())
        os.link(partial, final)
        with final.open("rb") as handle:
            os.fsync(handle.fileno())
        directory_fd = os.open(verified, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(directory_fd)
        finally:
            os.close(directory_fd)
        return {"path": final, "sha256": digest, "provenance": {"embedded": True, "verified": True, "manifest_label": MANIFEST_LABEL}}
    except FileExistsError as exc:
        raise VideoProvenanceError("canonical verified video already exists") from exc
    except (VideoProvenanceError, VideoProvenanceAborted):
        raise
    except Exception as exc:
        raise VideoProvenanceError("video provenance processing failed") from exc
    finally:
        shutil.rmtree(temp, ignore_errors=True)


watermark_sign_verify = process_video
