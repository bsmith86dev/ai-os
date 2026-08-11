"""Fail-closed contracts for video provenance and verified file serving."""

from __future__ import annotations

import json
import asyncio
import hashlib
import os
import sys
import uuid
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPOSITORY_ROOT))
sys.path.insert(0, str(REPOSITORY_ROOT / "orchestrator"))

from jobs import Job, JobStatus, JobType
from orchestrator.video_files import VideoFileUnavailable, resolve_verified_video
from safety.video_provenance import (
    VideoProvenanceAborted,
    VideoProvenanceError,
    process_video,
)
from tests.hermetic_orchestrator import load_hermetic_orchestrator_main


main = load_hermetic_orchestrator_main()
MANIFEST_LABEL = "ai-os.local.video"


class RecordingRunner:
    """Fake only external binaries while exercising real filesystem publication."""

    def __init__(self, *, fail=None, malformed_report=False, secret_stderr=False):
        self.calls: list[list[str]] = []
        self.envs: list[dict | None] = []
        self.manifests: list[dict] = []
        self.fail = fail
        self.malformed_report = malformed_report
        self.secret_stderr = secret_stderr

    async def __call__(self, args, **kwargs):
        command = [str(value) for value in args]
        self.calls.append(command)
        self.envs.append(kwargs.get("env"))
        executable = Path(command[0]).name
        operation = "ffprobe" if executable == "ffprobe" else ("ffmpeg" if executable == "ffmpeg" else (
            "sign" if "-m" in command else "verify"
        ))
        if operation == self.fail:
            return SimpleNamespace(
                returncode=1,
                stdout="",
                stderr=(
                    "/run/secrets/c2pa/private-key.pem key material"
                    if self.secret_stderr
                    else "external tool failed"
                ),
            )
        if operation == "ffmpeg":
            Path(command[-1]).write_bytes(b"watermarked-h264-mp4")
            return SimpleNamespace(returncode=0, stdout="", stderr="")
        if operation == "ffprobe":
            return SimpleNamespace(returncode=0, stdout=json.dumps({
                "format": {"format_name": "mov,mp4,m4a,3gp,3g2,mj2", "duration": "5.0625"},
                "streams": [{"codec_type": "video", "codec_name": "h264", "width": 832, "height": 480, "avg_frame_rate": "16/1", "nb_frames": "81"}],
            }), stderr="")
        if operation == "sign":
            manifest_path = Path(command[command.index("-m") + 1])
            self.manifests.append(json.loads(manifest_path.read_text()))
            output = Path(command[command.index("-o") + 1])
            output.write_bytes(b"c2pa-signed-mp4")
            return SimpleNamespace(returncode=0, stdout="", stderr="")

        claim_label = self.manifests[0]["label"]
        report = {
            "active_manifest": claim_label,
            "validation_state": "Valid",
            "manifests": {claim_label: {
                "assertion_store": {"ai-os.video": self.manifests[0]["assertions"][1]["data"]},
            }},
        }
        stdout = "not-json" if self.malformed_report else json.dumps(report)
        return SimpleNamespace(returncode=0, stdout=stdout, stderr="")


def _kwargs(raw_root: Path, verified_root: Path, source: Path, runner, event_writer):
    secrets_root = raw_root.parent / "c2pa"
    secrets_root.mkdir(exist_ok=True)
    key_path = secrets_root / "private-key.pem"
    certificate_path = secrets_root / "certificate.pem"
    trust_anchor_path = secrets_root / "root-certificate.pem"
    key_path.write_text("test key")
    certificate_path.write_text("test certificate")
    trust_anchor_path.write_text("test root certificate")
    key_path.chmod(0o600)
    return {
        "source_path": source,
        "job_id": str(uuid.uuid4()),
        "prompt_id": "prompt-123",
        "prompt": "waves at dawn",
        "preset": "fast",
        "model": "wan2.1_t2v_1.3B_fp16.safetensors",
        "workflow": "wan21_t2v_fast_api.json",
        "seed": 1234,
        "width": 832,
        "height": 480,
        "frames": 81,
        "fps": 16,
        "raw_root": raw_root,
        "verified_root": verified_root,
        "key_path": str(key_path),
        "certificate_path": str(certificate_path),
        "trust_anchor_path": str(trust_anchor_path),
        "runner": runner,
        "event_writer": event_writer,
    }


def test_process_video_watermarks_signs_verifies_and_atomically_publishes(tmp_path):
    raw_root = tmp_path / "raw"
    verified_root = tmp_path / "verified"
    raw_root.mkdir()
    verified_root.mkdir()
    source = raw_root / "source.mp4"
    source.write_bytes(b"raw")
    runner = RecordingRunner()
    events = []
    kwargs = _kwargs(raw_root, verified_root, source, runner, events.append)

    result = asyncio.run(process_video(**kwargs))

    canonical = verified_root / f"aios_video_{kwargs['job_id']}.mp4"
    assert result == {
        "path": canonical,
        "sha256": "d9f2303be428206e8645bcd56e9a277577e7f113134f1e650e8267178adbd047",
        "provenance": {
            "embedded": True,
            "verified": True,
            "manifest_label": MANIFEST_LABEL,
        },
    }
    assert canonical.read_bytes() == b"c2pa-signed-mp4"
    assert not list(verified_root.glob("*.partial.mp4"))
    assert source.read_bytes() == b"raw"

    ffmpeg = runner.calls[1]
    assert ffmpeg[0] == "ffmpeg"
    assert ffmpeg[ffmpeg.index("-c:v") + 1] == "libx264"
    assert ffmpeg[ffmpeg.index("-movflags") + 1] == "+faststart"
    assert any("AI-generated | ai-os" in value for value in ffmpeg)
    assert ffmpeg[-1] != str(source)

    sign = runner.calls[2]
    assert sign[0] == "c2patool"
    assert sign[sign.index("-m") + 1].endswith("/manifest.json")
    assert sign[sign.index("-o") + 1].endswith(".partial.mp4")

    verify = runner.calls[3]
    assert verify[0] == "c2patool"
    assert verify[1].endswith(".partial.mp4")
    assert "--trust" not in verify
    assert "--trust_anchors" not in verify
    assert "--allowed_list" not in verify
    assert "--json" not in verify
    verify_env = runner.envs[3]
    assert verify_env["C2PATOOL_TRUST_ANCHORS"] == kwargs["trust_anchor_path"]
    assert verify_env["C2PATOOL_ALLOWED_LIST"] == kwargs["trust_anchor_path"]
    assert events and events[0]["event_type"] == "generation"
    assert events[0]["data"]["verification"] == {
        "embedded": True,
        "verified": True,
        "manifest_label": MANIFEST_LABEL,
    }
    assert events[0]["data"]["kind"] == "video"
    assert events[0]["data"]["output_file"] == str(canonical)

    manifest_text = json.dumps(runner.manifests[0])
    assert runner.manifests[0]["label"].startswith("urn:c2pa:")
    assert runner.manifests[0]["claim_generator"] == "ai-os/1.0"
    assert "trainedAlgorithmicMedia" in manifest_text
    assert "waves at dawn" in manifest_text
    assert runner.manifests[0]["private_key"] == kwargs["key_path"]
    assert runner.manifests[0]["sign_cert"] == kwargs["certificate_path"]
    assert "/run/secrets" not in json.dumps(result, default=str)


@pytest.mark.parametrize("failure", ["ffprobe", "ffmpeg", "sign", "verify"])
def test_external_tool_failure_is_fatal_and_sanitized(tmp_path, failure):
    raw_root = tmp_path / "raw"
    verified_root = tmp_path / "verified"
    raw_root.mkdir()
    verified_root.mkdir()
    source = raw_root / "source.mp4"
    source.write_bytes(b"raw")
    runner = RecordingRunner(fail=failure, secret_stderr=True)
    kwargs = _kwargs(raw_root, verified_root, source, runner, lambda _event: None)

    with pytest.raises(VideoProvenanceError) as raised:
        asyncio.run(process_video(**kwargs))

    assert "/run/secrets" not in str(raised.value)
    assert "key material" not in str(raised.value)
    assert not list(verified_root.glob("aios_video_*.mp4"))
    assert not list(verified_root.glob("*.partial.mp4"))


def test_malformed_verification_report_is_fatal(tmp_path):
    raw_root = tmp_path / "raw"
    verified_root = tmp_path / "verified"
    raw_root.mkdir()
    verified_root.mkdir()
    source = raw_root / "source.mp4"
    source.write_bytes(b"raw")
    kwargs = _kwargs(
        raw_root,
        verified_root,
        source,
        RecordingRunner(malformed_report=True),
        lambda _event: None,
    )

    with pytest.raises(VideoProvenanceError, match="verification report"):
        asyncio.run(process_video(**kwargs))

    assert not list(verified_root.glob("aios_video_*.mp4"))
    assert not list(verified_root.glob("*.partial.mp4"))


def test_event_write_failure_prevents_publication(tmp_path):
    raw_root = tmp_path / "raw"
    verified_root = tmp_path / "verified"
    raw_root.mkdir()
    verified_root.mkdir()
    source = raw_root / "source.mp4"
    source.write_bytes(b"raw")

    def fail_event(_event):
        raise OSError("event log unavailable")

    kwargs = _kwargs(raw_root, verified_root, source, RecordingRunner(), fail_event)

    with pytest.raises(VideoProvenanceError, match="provenance event"):
        asyncio.run(process_video(**kwargs))

    assert not list(verified_root.glob("aios_video_*.mp4"))
    assert not list(verified_root.glob("*.partial.mp4"))


def test_raw_and_verified_roots_must_be_separate_and_contained(tmp_path):
    raw_root = tmp_path / "raw"
    verified_root = tmp_path / "verified"
    outside = tmp_path / "outside"
    raw_root.mkdir()
    verified_root.mkdir()
    outside.mkdir()
    outside_source = outside / "source.mp4"
    outside_source.write_bytes(b"raw")
    runner = RecordingRunner()

    escaping = _kwargs(
        raw_root, verified_root, outside_source, runner, lambda _event: None
    )
    with pytest.raises(VideoProvenanceError, match="raw staging root"):
        asyncio.run(process_video(**escaping))

    source = raw_root / "source.mp4"
    source.write_bytes(b"raw")
    same_root = _kwargs(raw_root, raw_root, source, runner, lambda _event: None)
    with pytest.raises(VideoProvenanceError, match="must be separate"):
        asyncio.run(process_video(**same_root))

    assert runner.calls == []


def test_missing_signing_identity_is_fatal_before_tools_run(tmp_path):
    raw_root = tmp_path / "raw"
    verified_root = tmp_path / "verified"
    raw_root.mkdir()
    verified_root.mkdir()
    source = raw_root / "source.mp4"
    source.write_bytes(b"raw")
    runner = RecordingRunner()
    kwargs = _kwargs(raw_root, verified_root, source, runner, lambda _event: None)
    Path(kwargs["key_path"]).unlink()

    with pytest.raises(VideoProvenanceError, match="signing identity"):
        asyncio.run(process_video(**kwargs))


def test_missing_trust_anchor_is_fatal_before_tools_run(tmp_path):
    raw_root = tmp_path / "raw"
    verified_root = tmp_path / "verified"
    raw_root.mkdir()
    verified_root.mkdir()
    source = raw_root / "source.mp4"
    source.write_bytes(b"raw")
    runner = RecordingRunner()
    kwargs = _kwargs(raw_root, verified_root, source, runner, lambda _event: None)
    Path(kwargs["trust_anchor_path"]).unlink()

    with pytest.raises(VideoProvenanceError, match="signing identity"):
        asyncio.run(process_video(**kwargs))
    assert runner.calls == []

    assert runner.calls == []


def test_group_readable_private_key_is_rejected(tmp_path):
    raw_root = tmp_path / "raw"
    verified_root = tmp_path / "verified"
    raw_root.mkdir(); verified_root.mkdir()
    source = raw_root / "source.mp4"; source.write_bytes(b"raw")
    runner = RecordingRunner()
    kwargs = _kwargs(raw_root, verified_root, source, runner, lambda _event: None)
    Path(kwargs["key_path"]).chmod(0o640)
    with pytest.raises(VideoProvenanceError, match="insecure"):
        asyncio.run(process_video(**kwargs))
    assert runner.calls == []


def test_tool_outputs_use_a_private_unique_directory_without_overwrite(tmp_path):
    raw_root = tmp_path / "raw"
    verified_root = tmp_path / "verified"
    raw_root.mkdir()
    verified_root.mkdir()
    source = raw_root / "source.mp4"
    source.write_bytes(b"raw")
    runner = RecordingRunner()
    kwargs = _kwargs(raw_root, verified_root, source, runner, lambda _event: None)
    asyncio.run(process_video(**kwargs))
    ffmpeg = runner.calls[1]
    temporary = Path(ffmpeg[-1]).parent
    assert temporary.parent == verified_root
    assert temporary.name.startswith(".video-")
    assert "-y" not in ffmpeg
    assert not temporary.exists()


def test_default_event_writer_appends_valid_json_before_publication(
    monkeypatch, tmp_path
):
    raw_root = tmp_path / "raw"
    verified_root = tmp_path / "verified"
    raw_root.mkdir()
    verified_root.mkdir()
    source = raw_root / "source.mp4"
    source.write_bytes(b"raw")
    events_path = tmp_path / "memory" / "events.jsonl"
    monkeypatch.setenv("MEMORY_EVENTS_PATH", str(events_path))
    kwargs = _kwargs(raw_root, verified_root, source, RecordingRunner(), None)
    kwargs.pop("event_writer")

    result = asyncio.run(process_video(**kwargs))

    event = json.loads(events_path.read_text())
    assert event["event_type"] == "generation"
    assert event["data"]["kind"] == "video"
    assert event["data"]["output_file"] == str(result["path"])


def test_async_tool_is_cancelled_without_blocking_event_loop(tmp_path):
    raw_root = tmp_path / "raw"; verified_root = tmp_path / "verified"
    raw_root.mkdir(); verified_root.mkdir()
    source = raw_root / "source.mp4"; source.write_bytes(b"raw")
    abort = asyncio.Event()
    ticks = []

    async def slow_runner(_command, **_kwargs):
        await asyncio.sleep(10)

    kwargs = _kwargs(raw_root, verified_root, source, slow_runner, lambda _event: None)
    kwargs["abort"] = abort

    async def scenario():
        task = asyncio.create_task(process_video(**kwargs))
        await asyncio.sleep(0)
        ticks.append("responsive")
        abort.set()
        with pytest.raises(VideoProvenanceAborted):
            await asyncio.wait_for(task, timeout=0.5)

    asyncio.run(scenario())
    assert ticks == ["responsive"]
    assert not list(verified_root.glob("aios_video_*.mp4"))


def test_existing_canonical_final_is_never_overwritten(tmp_path):
    raw_root = tmp_path / "raw"; verified_root = tmp_path / "verified"
    raw_root.mkdir(); verified_root.mkdir()
    source = raw_root / "source.mp4"; source.write_bytes(b"raw")
    kwargs = _kwargs(raw_root, verified_root, source, RecordingRunner(), lambda _event: None)
    final = verified_root / f"aios_video_{kwargs['job_id']}.mp4"
    final.write_bytes(b"preserve-me")
    with pytest.raises(VideoProvenanceError, match="already exists"):
        asyncio.run(process_video(**kwargs))
    assert final.read_bytes() == b"preserve-me"


def _job(job_id: str, verified=True, *, status=JobStatus.DONE, kind=JobType.VIDEO):
    filename = f"aios_video_{job_id}.mp4"
    return Job(
        id=job_id,
        type=kind,
        status=status,
        params={"prompt": "waves", "preset": "fast", "seed": 1},
        result={
            "files": [filename],
            "host_paths": [
                f"data/video/verified/{filename}"
            ],
            "view_urls": [f"http://127.0.0.1:8001/v1/jobs/{job_id}/video"],
            "provenance": {
                "embedded": bool(verified),
                "verified": bool(verified),
                "manifest_label": MANIFEST_LABEL,
            },
            "sha256": "",
        },
        created_at=datetime.utcnow(),
        updated_at=datetime.utcnow(),
    )


def test_resolver_serves_only_canonical_verified_final(tmp_path):
    job_id = str(uuid.uuid4())
    final = tmp_path / f"aios_video_{job_id}.mp4"
    final.write_bytes(b"signed")
    job = _job(job_id)
    job.result["sha256"] = hashlib.sha256(b"signed").hexdigest()

    opened = resolve_verified_video(job_id, job, tmp_path)
    try:
        assert opened.file.read() == b"signed"
        assert opened.filename == final.name
    finally:
        opened.close()


@pytest.mark.parametrize(
    "mutation",
    ["raw", "partial", "missing", "noncanonical", "wrong_type", "not_done", "unverified", "digest"],
)
def test_resolver_refuses_every_unverified_or_noncanonical_case(tmp_path, mutation):
    job_id = str(uuid.uuid4())
    final = tmp_path / f"aios_video_{job_id}.mp4"
    final.write_bytes(b"signed")
    job = _job(job_id)
    job.result["sha256"] = hashlib.sha256(b"signed").hexdigest()
    lookup_id = job_id

    if mutation == "raw":
        job.result["host_paths"] = [f"data/comfyui/output/video/{final.name}"]
    elif mutation == "partial":
        job.result["files"] = [f".{final.stem}.partial.mp4"]
    elif mutation == "missing":
        final.unlink()
    elif mutation == "noncanonical":
        job.result["files"] = ["video.mp4"]
    elif mutation == "wrong_type":
        job.type = JobType.IMAGE
    elif mutation == "not_done":
        job.status = JobStatus.RUNNING
    elif mutation == "unverified":
        job.result["provenance"]["verified"] = False
    elif mutation == "digest":
        job.result["sha256"] = "0" * 64

    with pytest.raises(VideoFileUnavailable):
        resolve_verified_video(lookup_id, job, tmp_path)


def test_video_download_endpoint_uses_verified_resolver(monkeypatch, tmp_path):
    job_id = str(uuid.uuid4())
    final = tmp_path / f"aios_video_{job_id}.mp4"
    final.write_bytes(b"signed")

    class Bus:
        async def get(self, requested):
            assert requested == job_id
            job = _job(job_id)
            job.result["sha256"] = hashlib.sha256(b"signed").hexdigest()
            return job

    monkeypatch.setattr(main, "bus", Bus())
    monkeypatch.setattr(main, "VERIFIED_VIDEO_DIR", tmp_path)
    client = TestClient(main.app, raise_server_exceptions=False)

    response = client.get(f"/v1/jobs/{job_id}/video")

    assert response.status_code == 200
    assert response.content == b"signed"
    assert response.headers["content-type"] == "video/mp4"


def test_video_download_endpoint_never_accepts_a_request_path(monkeypatch, tmp_path):
    requested = str(uuid.uuid4())

    class Bus:
        async def get(self, _requested):
            return None

    monkeypatch.setattr(main, "bus", Bus())
    monkeypatch.setattr(main, "VERIFIED_VIDEO_DIR", tmp_path)
    client = TestClient(main.app, raise_server_exceptions=False)

    response = client.get(
        f"/v1/jobs/{requested}/video",
        params={"path": "/run/secrets/c2pa/private-key.pem"},
    )

    assert response.status_code == 404
    assert "/run/secrets" not in response.text
