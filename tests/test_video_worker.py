"""Video executor and job-worker lifecycle contracts without GPU or network."""

from __future__ import annotations

import asyncio
import importlib
import importlib.util
import json
import sys
import threading
import time
import uuid
from collections import deque
from pathlib import Path
from types import SimpleNamespace

import pytest


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
JOB_WORKER_ROOT = REPOSITORY_ROOT / "services" / "job-worker"
sys.path.insert(0, str(JOB_WORKER_ROOT))


VIDEO_SPEC = importlib.util.find_spec("video")
video = importlib.import_module("video") if VIDEO_SPEC else None
worker = importlib.import_module("worker")


class FakeResponse:
    def __init__(self, payload=None, status_code=200, text=""):
        self._payload = payload
        self.status_code = status_code
        self.text = text

    def json(self):
        if isinstance(self._payload, Exception):
            raise self._payload
        return self._payload

    def raise_for_status(self):
        if self.status_code >= 400:
            raise RuntimeError(f"HTTP {self.status_code}")


class FakeHttp:
    def __init__(self, *, prompt=None, histories=()):
        self.prompt = (
            prompt if prompt is not None else FakeResponse({"prompt_id": "prompt-123"})
        )
        self.histories = deque(histories)
        self.submitted = []
        self.interrupts = []

    def post(self, url, **kwargs):
        if url.endswith("/prompt"):
            self.submitted.append(kwargs["json"])
            return self.prompt
        if url.endswith("/interrupt"):
            self.interrupts.append(kwargs.get("json"))
            return FakeResponse({})
        raise AssertionError(f"unexpected POST {url}")

    def get(self, url, **_kwargs):
        if not self.histories:
            return FakeResponse({})
        item = self.histories.popleft()
        return item if isinstance(item, FakeResponse) else FakeResponse(item)


class SequencedKV:
    def __init__(self, states):
        self.states = deque(states)
        self.last = states[-1]

    async def get(self, _key):
        if self.states:
            self.last = self.states.popleft()
        return SimpleNamespace(value=json.dumps(self.last).encode(), revision=1)


def run(coro):
    return asyncio.run(coro)


def complete_history(descriptor, *, key="videos", prompt_id="prompt-123"):
    return {
        prompt_id: {
            "status": {"status_str": "success", "completed": True, "messages": []},
            "outputs": {"50": {key: [descriptor]}},
        }
    }


def output_descriptor(filename="raw.mp4", subfolder=""):
    return {"filename": filename, "subfolder": subfolder, "type": "output"}


def make_postprocessor(output_root, calls):
    async def postprocess(**kwargs):
        calls.append(kwargs)
        final_path = output_root / f"aios_video_{kwargs['job_id']}.mp4"
        final_path.write_bytes(b"signed-final")
        return {
            "path": final_path,
            "sha256": "0" * 64,
            "provenance": {
                "embedded": True,
                "verified": True,
                "manifest_label": "ai-os.local.video",
            },
        }

    return postprocess


def execute_success(tmp_path, *, key="videos"):
    raw_root = tmp_path / "raw"
    verified_root = tmp_path / "verified"
    raw_root.mkdir()
    verified_root.mkdir()
    raw = raw_root / "raw.mp4"
    raw.write_bytes(b"raw")
    calls = []
    http = FakeHttp(histories=[complete_history(output_descriptor(), key=key)])
    kv = SequencedKV([{"status": "running"}, {"status": "running"}])
    job_id = str(uuid.uuid4())
    result = run(
        video.execute_video_job(
            job_id,
            {"prompt": "waves at dawn", "preset": "fast", "seed": 1234},
            kv,
            make_postprocessor(verified_root, calls),
            http_client=http,
            output_dir=raw_root,
            verified_dir=verified_root,
            public_url="http://127.0.0.1:8001",
            host_output_prefix="data/video/verified",
            poll_interval=0,
        )
    )
    return result, http, calls, job_id


def test_video_executor_module_exists():
    """Removing the executor module must break the video execution contract."""

    assert VIDEO_SPEC is not None


@pytest.mark.skipif(video is None, reason="video executor not implemented")
def test_executor_submits_the_fixed_graph_and_returns_exact_safe_result(tmp_path):
    result, http, calls, job_id = execute_success(tmp_path)

    assert len(http.submitted) == 1
    graph = http.submitted[0]["prompt"]
    assert graph["6"]["inputs"]["text"] == "waves at dawn"
    assert graph["3"]["inputs"]["seed"] == 1234
    assert http.submitted[0]["client_id"]
    assert calls[0]["source_path"] == tmp_path / "raw" / "raw.mp4"
    assert result == {
        "preset": "fast",
        "workflow": "wan21_t2v_fast_api.json",
        "model": "wan2.1_t2v_1.3B_fp16.safetensors",
        "seed": 1234,
        "width": 832,
        "height": 480,
        "frames": 81,
        "fps": 16,
        "duration_seconds": 5.0625,
        "files": [f"aios_video_{job_id}.mp4"],
        "host_paths": [
            f"data/video/verified/aios_video_{job_id}.mp4"
        ],
        "view_urls": [
            f"http://127.0.0.1:8001/v1/jobs/{job_id}/video"
        ],
        "sha256": "0" * 64,
        "provenance": {
            "embedded": True,
            "verified": True,
            "manifest_label": "ai-os.local.video",
        },
    }
    assert "secret" not in json.dumps(result).lower()


@pytest.mark.skipif(video is None, reason="video executor not implemented")
@pytest.mark.parametrize(
    "public_url",
    ["https://example.com", "http://localhost.evil.invalid:8188"],
)
def test_executor_never_publishes_a_non_local_view_url(tmp_path, public_url):
    (tmp_path / "raw.mp4").write_bytes(b"raw")

    with pytest.raises(video.VideoExecutionError, match="localhost"):
        run(
            video.execute_video_job(
                str(uuid.uuid4()),
                {"prompt": "waves", "preset": "fast", "seed": 1},
                SequencedKV([{"status": "running"}]),
                make_postprocessor(tmp_path, []),
                http_client=FakeHttp(
                    histories=[complete_history(output_descriptor())]
                ),
                output_dir=tmp_path,
                public_url=public_url,
                poll_interval=0,
            )
        )


@pytest.mark.skipif(video is None, reason="video executor not implemented")
@pytest.mark.parametrize("host_prefix", ["/run/secrets/c2pa", "../private"])
def test_executor_rejects_an_unsafe_host_metadata_prefix(tmp_path, host_prefix):
    (tmp_path / "raw.mp4").write_bytes(b"raw")

    with pytest.raises(video.VideoExecutionError, match="host output prefix"):
        run(
            video.execute_video_job(
                str(uuid.uuid4()),
                {"prompt": "waves", "preset": "fast", "seed": 1},
                SequencedKV([{"status": "running"}]),
                make_postprocessor(tmp_path, []),
                http_client=FakeHttp(
                    histories=[complete_history(output_descriptor())]
                ),
                output_dir=tmp_path,
                host_output_prefix=host_prefix,
                poll_interval=0,
            )
        )


@pytest.mark.skipif(video is None, reason="video executor not implemented")
@pytest.mark.parametrize(
    "host_prefix",
    [r"data\private", "C:private", "data/line\nbreak"],
)
def test_executor_rejects_ambiguous_host_metadata_characters(
    tmp_path, host_prefix
):
    (tmp_path / "raw.mp4").write_bytes(b"raw")

    with pytest.raises(video.VideoExecutionError, match="host output prefix"):
        run(
            video.execute_video_job(
                str(uuid.uuid4()),
                {"prompt": "waves", "preset": "fast", "seed": 1},
                SequencedKV([{"status": "running"}]),
                make_postprocessor(tmp_path, []),
                http_client=FakeHttp(
                    histories=[complete_history(output_descriptor())]
                ),
                output_dir=tmp_path,
                host_output_prefix=host_prefix,
                poll_interval=0,
            )
        )


@pytest.mark.skipif(video is None, reason="video executor not implemented")
def test_final_video_must_be_directly_beneath_verified_root(tmp_path):
    (tmp_path / "raw.mp4").write_bytes(b"raw")
    final_dir = tmp_path / "signed clips"
    final_dir.mkdir()

    async def postprocess(**kwargs):
        final_path = final_dir / f"aios_video_{kwargs['job_id']}.mp4"
        final_path.write_bytes(b"signed")
        return {
            "path": final_path,
            "sha256": "0" * 64,
            "provenance": {
                "embedded": True,
                "verified": True,
                "manifest_label": "ai-os.local.video",
            },
        }

    job_id = str(uuid.uuid4())
    with pytest.raises(video.VideoExecutionError, match="verified root"):
        run(
            video.execute_video_job(
                job_id,
                {"prompt": "waves", "preset": "fast", "seed": 1},
                SequencedKV([{"status": "running"}]),
                postprocess,
                http_client=FakeHttp(
                    histories=[complete_history(output_descriptor())]
                ),
                output_dir=tmp_path,
                verified_dir=tmp_path,
                poll_interval=0,
            )
        )


@pytest.mark.skipif(video is None, reason="video executor not implemented")
def test_default_postprocessor_fails_closed_when_provenance_tools_fail(tmp_path):
    (tmp_path / "raw.mp4").write_bytes(b"unsigned")

    with pytest.raises(
        video.VideoExecutionError,
        match="provenance processing failed",
    ):
        run(
            video.execute_video_job(
                str(uuid.uuid4()),
                {"prompt": "waves", "preset": "fast", "seed": 1},
                SequencedKV([{"status": "running"}]),
                http_client=FakeHttp(
                    histories=[complete_history(output_descriptor())]
                ),
                output_dir=tmp_path,
                poll_interval=0,
            )
        )


@pytest.mark.skipif(video is None, reason="video executor not implemented")
def test_unverified_postprocessor_output_is_never_published(tmp_path):
    (tmp_path / "raw.mp4").write_bytes(b"raw")

    async def unverified(**kwargs):
        final = tmp_path / f"aios_video_{kwargs['job_id']}.mp4"
        final.write_bytes(b"unsigned")
        return {
            "path": final,
            "sha256": "0" * 64,
            "provenance": {
                "embedded": False,
                "verified": False,
                "manifest_label": "ai-os.local.video",
            },
        }

    with pytest.raises(video.VideoExecutionError, match="verification"):
        run(
            video.execute_video_job(
                str(uuid.uuid4()),
                {"prompt": "waves", "preset": "fast", "seed": 1},
                SequencedKV([{"status": "running"}]),
                unverified,
                http_client=FakeHttp(
                    histories=[complete_history(output_descriptor())]
                ),
                output_dir=tmp_path,
                poll_interval=0,
            )
        )


@pytest.mark.skipif(video is None, reason="video executor not implemented")
def test_postprocessor_must_return_the_job_scoped_canonical_final_name(tmp_path):
    (tmp_path / "raw.mp4").write_bytes(b"raw")

    async def wrong_name(**_kwargs):
        final = tmp_path / "another-contained-file.mp4"
        final.write_bytes(b"signed")
        return {
            "path": final,
            "sha256": "0" * 64,
            "provenance": {
                "embedded": True,
                "verified": True,
                "manifest_label": "ai-os.local.video",
            },
        }

    with pytest.raises(video.VideoExecutionError, match="canonical final filename"):
        run(
            video.execute_video_job(
                str(uuid.uuid4()),
                {"prompt": "waves", "preset": "fast", "seed": 1},
                SequencedKV([{"status": "running"}]),
                wrong_name,
                http_client=FakeHttp(
                    histories=[complete_history(output_descriptor())]
                ),
                output_dir=tmp_path,
                poll_interval=0,
            )
        )


@pytest.mark.skipif(video is None, reason="video executor not implemented")
@pytest.mark.parametrize("directory", [r"..\secrets", r"signed\..\secrets"])
def test_final_relative_path_rejects_ambiguous_directory_components(
    tmp_path, directory
):
    (tmp_path / "raw.mp4").write_bytes(b"raw")
    final_dir = tmp_path / directory
    final_dir.mkdir()

    async def postprocess(**kwargs):
        final = final_dir / f"aios_video_{kwargs['job_id']}.mp4"
        final.write_bytes(b"signed")
        return {
            "path": final,
            "sha256": "0" * 64,
            "provenance": {
                "embedded": True,
                "verified": True,
                "manifest_label": "ai-os.local.video",
            },
        }

    with pytest.raises(video.VideoExecutionError, match="final video path"):
        run(
            video.execute_video_job(
                str(uuid.uuid4()),
                {"prompt": "waves", "preset": "fast", "seed": 1},
                SequencedKV([{"status": "running"}]),
                postprocess,
                http_client=FakeHttp(
                    histories=[complete_history(output_descriptor())]
                ),
                output_dir=tmp_path,
                poll_interval=0,
            )
        )


@pytest.mark.skipif(video is None, reason="video executor not implemented")
@pytest.mark.parametrize(
    ("filename", "subfolder"),
    [
        (r"raw\escape.mp4", ""),
        ("C:raw.mp4", ""),
        ("raw\nclip.mp4", ""),
        ("raw.mp4", r"folder\escape"),
        ("raw.mp4", "C:folder"),
        ("raw.mp4", "line\nbreak"),
    ],
)
def test_comfy_output_rejects_ambiguous_or_control_characters(
    tmp_path, filename, subfolder
):
    output_parent = tmp_path / subfolder if subfolder else tmp_path
    output_parent.mkdir(parents=True, exist_ok=True)
    (output_parent / filename).write_bytes(b"raw")

    with pytest.raises(video.VideoExecutionError, match="output path"):
        run(
            video.execute_video_job(
                str(uuid.uuid4()),
                {"prompt": "waves", "preset": "fast", "seed": 1},
                SequencedKV([{"status": "running"}]),
                make_postprocessor(tmp_path, []),
                http_client=FakeHttp(
                    histories=[
                        complete_history(output_descriptor(filename, subfolder))
                    ]
                ),
                output_dir=tmp_path,
                poll_interval=0,
            )
        )


@pytest.mark.skipif(video is None, reason="video executor not implemented")
def test_sync_postprocessor_does_not_block_an_independent_ticker(tmp_path):
    (tmp_path / "raw.mp4").write_bytes(b"raw")
    job_id = str(uuid.uuid4())
    ticks = []
    stop = asyncio.Event()

    def slow_postprocess(**kwargs):
        time.sleep(0.05)
        final = tmp_path / f"aios_video_{kwargs['job_id']}.mp4"
        final.write_bytes(b"signed")
        return {
            "path": final,
            "sha256": "0" * 64,
            "provenance": {
                "embedded": True,
                "verified": True,
                "manifest_label": "ai-os.local.video",
            },
        }

    async def ticker():
        while not stop.is_set():
            ticks.append(True)
            await asyncio.sleep(0.001)

    async def scenario():
        ticker_task = asyncio.create_task(ticker())
        try:
            return await video.execute_video_job(
                job_id,
                {"prompt": "waves", "preset": "fast", "seed": 1},
                SequencedKV([{"status": "running"}]),
                slow_postprocess,
                http_client=FakeHttp(
                    histories=[complete_history(output_descriptor())]
                ),
                output_dir=tmp_path,
                poll_interval=0,
            )
        finally:
            stop.set()
            await ticker_task

    result = run(scenario())

    assert result["files"] == [f"aios_video_{job_id}.mp4"]
    assert len(ticks) >= 5


@pytest.mark.skipif(video is None, reason="video executor not implemented")
def test_lease_loss_after_postprocessing_interrupts_and_publishes_nothing(tmp_path):
    (tmp_path / "raw.mp4").write_bytes(b"raw")
    lease_lost = asyncio.Event()
    http = FakeHttp(histories=[complete_history(output_descriptor())])

    def lose_lease(**kwargs):
        final = tmp_path / f"aios_video_{kwargs['job_id']}.mp4"
        final.write_bytes(b"signed-but-unpublishable")
        lease_lost.set()
        return {
            "path": final,
            "sha256": "0" * 64,
            "provenance": {
                "embedded": True,
                "verified": True,
                "manifest_label": "ai-os.local.video",
            },
        }

    with pytest.raises(video.VideoExecutionError, match="GPU lease was lost"):
        run(
            video.execute_video_job(
                str(uuid.uuid4()),
                {"prompt": "waves", "preset": "fast", "seed": 1},
                SequencedKV([{"status": "running"}]),
                lose_lease,
                http_client=http,
                output_dir=tmp_path,
                poll_interval=0,
                lease_lost_event=lease_lost,
            )
        )

    assert http.interrupts == [{"prompt_id": "prompt-123"}]


@pytest.mark.skipif(video is None, reason="video executor not implemented")
def test_postprocessor_exception_is_sanitized(tmp_path):
    sentinel = "/run/secrets/c2pa/private.pem https://user:pass@example.invalid"
    (tmp_path / "raw.mp4").write_bytes(b"raw")

    def explode(**_kwargs):
        raise RuntimeError(sentinel)

    with pytest.raises(video.VideoExecutionError) as caught:
        run(
            video.execute_video_job(
                str(uuid.uuid4()),
                {"prompt": "waves", "preset": "fast", "seed": 1},
                SequencedKV([{"status": "running"}]),
                explode,
                http_client=FakeHttp(
                    histories=[complete_history(output_descriptor())]
                ),
                output_dir=tmp_path,
                poll_interval=0,
            )
        )

    assert str(caught.value) == "video provenance processing failed"
    assert sentinel not in str(caught.value)


@pytest.mark.skipif(video is None, reason="video executor not implemented")
@pytest.mark.parametrize("key", ["videos", "gifs", "images"])
def test_history_compatibility_keys_accept_one_mp4(tmp_path, key):
    result, _http, _calls, _job_id = execute_success(tmp_path, key=key)

    assert result["files"][0].endswith(".mp4")


@pytest.mark.skipif(video is None, reason="video executor not implemented")
@pytest.mark.parametrize(
    ("history", "message"),
    [
        (
            {
                "prompt-123": {
                    "status": {"status_str": "success", "completed": True},
                    "outputs": {},
                }
            },
            "exactly one MP4",
        ),
        (
            complete_history(
                [output_descriptor("one.mp4"), output_descriptor("two.mp4")]
            ),
            "exactly one MP4",
        ),
        (complete_history(output_descriptor("raw.png")), "must be an MP4"),
        (
            complete_history(
                {"filename": "raw.mp4", "subfolder": "", "type": "temp"}
            ),
            "must have output type",
        ),
        ({"prompt-123": {"outputs": []}}, "malformed"),
        ({"prompt-123": {"outputs": {"50": {"videos": ["raw.mp4"]}}}}, "malformed"),
        ([], "malformed"),
    ],
)
def test_malformed_or_unsafe_history_is_rejected(tmp_path, history, message):
    # The multiple-output fixture is built separately because a descriptor list
    # cannot be passed through complete_history's single-descriptor helper.
    if isinstance(history, dict):
        outputs = history.get("prompt-123", {}).get("outputs")
        if isinstance(outputs, dict):
            descriptor = outputs.get("50", {}).get("videos")
            if descriptor and isinstance(descriptor[0], list):
                outputs["50"]["videos"] = descriptor[0]
                for name in ("one.mp4", "two.mp4"):
                    (tmp_path / name).write_bytes(b"raw")
    (tmp_path / "raw.mp4").write_bytes(b"raw")

    with pytest.raises(video.VideoExecutionError, match=message):
        run(
            video.execute_video_job(
                str(uuid.uuid4()),
                {"prompt": "waves", "preset": "fast", "seed": 1},
                SequencedKV([{"status": "running"}]),
                make_postprocessor(tmp_path, []),
                http_client=FakeHttp(histories=[history]),
                output_dir=tmp_path,
                poll_interval=0,
            )
        )


@pytest.mark.skipif(video is None, reason="video executor not implemented")
@pytest.mark.parametrize(
    ("filename", "subfolder"),
    [
        ("../escape.mp4", ""),
        ("/absolute.mp4", ""),
        ("raw.mp4", "../escape"),
        ("raw.mp4", "/absolute"),
    ],
)
def test_output_paths_cannot_escape_the_configured_root(
    tmp_path, filename, subfolder
):
    with pytest.raises(video.VideoExecutionError, match="output path"):
        run(
            video.execute_video_job(
                str(uuid.uuid4()),
                {"prompt": "waves", "preset": "fast", "seed": 1},
                SequencedKV([{"status": "running"}]),
                make_postprocessor(tmp_path, []),
                http_client=FakeHttp(
                    histories=[
                        complete_history(output_descriptor(filename, subfolder))
                    ]
                ),
                output_dir=tmp_path,
                poll_interval=0,
            )
        )


@pytest.mark.skipif(video is None, reason="video executor not implemented")
def test_symlinked_output_cannot_escape_the_configured_root(tmp_path):
    outside = tmp_path.parent / f"outside-{uuid.uuid4()}"
    outside.mkdir()
    (outside / "raw.mp4").write_bytes(b"raw")
    (tmp_path / "linked").symlink_to(outside, target_is_directory=True)

    with pytest.raises(video.VideoExecutionError, match="output path"):
        run(
            video.execute_video_job(
                str(uuid.uuid4()),
                {"prompt": "waves", "preset": "fast", "seed": 1},
                SequencedKV([{"status": "running"}]),
                make_postprocessor(tmp_path, []),
                http_client=FakeHttp(
                    histories=[complete_history(output_descriptor("raw.mp4", "linked"))]
                ),
                output_dir=tmp_path,
                poll_interval=0,
            )
        )


@pytest.mark.skipif(video is None, reason="video executor not implemented")
def test_submission_rejects_node_errors_and_missing_prompt_id(tmp_path):
    for payload, message in (
        ({"node_errors": {"3": "bad sampler"}}, "rejected workflow"),
        ({}, "prompt_id"),
    ):
        with pytest.raises(video.VideoExecutionError, match=message):
            run(
                video.execute_video_job(
                    str(uuid.uuid4()),
                    {"prompt": "waves", "preset": "fast", "seed": 1},
                    SequencedKV([{"status": "running"}]),
                    make_postprocessor(tmp_path, []),
                    http_client=FakeHttp(prompt=FakeResponse(payload)),
                    output_dir=tmp_path,
                    poll_interval=0,
                )
            )


@pytest.mark.skipif(video is None, reason="video executor not implemented")
def test_history_node_error_is_terminal(tmp_path):
    history = {
        "prompt-123": {
            "status": {
                "status_str": "error",
                "completed": False,
                "messages": [["execution_error", {"node_id": "3"}]],
            },
            "outputs": {},
        }
    }

    with pytest.raises(video.VideoExecutionError, match="execution failed"):
        run(
            video.execute_video_job(
                str(uuid.uuid4()),
                {"prompt": "waves", "preset": "fast", "seed": 1},
                SequencedKV([{"status": "running"}]),
                make_postprocessor(tmp_path, []),
                http_client=FakeHttp(histories=[history]),
                output_dir=tmp_path,
                poll_interval=0,
            )
        )


@pytest.mark.skipif(video is None, reason="video executor not implemented")
@pytest.mark.parametrize("status_str", ["queued", "pending", "running"])
def test_known_nonterminal_history_statuses_continue_polling(tmp_path, status_str):
    (tmp_path / "raw.mp4").write_bytes(b"raw")
    calls = []
    pending = {
        "prompt-123": {
            "status": {"status_str": status_str, "completed": False},
            "outputs": {},
        }
    }

    result = run(
        video.execute_video_job(
            str(uuid.uuid4()),
            {"prompt": "waves", "preset": "fast", "seed": 1},
            SequencedKV([{"status": "running"}] * 4),
            make_postprocessor(tmp_path, calls),
            http_client=FakeHttp(
                histories=[pending, complete_history(output_descriptor())]
            ),
            output_dir=tmp_path,
            poll_interval=0,
        )
    )

    assert result["files"][0].endswith(".mp4")
    assert len(calls) == 1


@pytest.mark.skipif(video is None, reason="video executor not implemented")
@pytest.mark.parametrize(
    "status",
    [
        None,
        [],
        {},
        {"status_str": "success"},
        {"status_str": "success", "completed": False},
        {"status_str": "running", "completed": True},
        {"status_str": "unknown", "completed": False},
    ],
)
def test_missing_malformed_or_inconsistent_history_status_fails_closed(
    tmp_path, status
):
    sentinel = "/run/secrets/private.pem https://user:pass@example.invalid"
    record = {
        "outputs": {"50": {"videos": [output_descriptor()]}},
        "diagnostic": sentinel,
    }
    if status is not None:
        record["status"] = status

    with pytest.raises(
        video.VideoExecutionError,
        match="^ComfyUI history status is malformed$",
    ) as caught:
        run(
            video.execute_video_job(
                str(uuid.uuid4()),
                {"prompt": "waves", "preset": "fast", "seed": 1},
                SequencedKV([{"status": "running"}] * 3),
                make_postprocessor(tmp_path, []),
                http_client=FakeHttp(histories=[{"prompt-123": record}]),
                output_dir=tmp_path,
                poll_interval=0,
            )
        )

    assert sentinel not in str(caught.value)


@pytest.mark.skipif(video is None, reason="video executor not implemented")
def test_poll_timeout_is_bounded(tmp_path):
    with pytest.raises(video.VideoExecutionError, match="timed out"):
        run(
            video.execute_video_job(
                str(uuid.uuid4()),
                {"prompt": "waves", "preset": "fast", "seed": 1},
                SequencedKV([{"status": "running"}]),
                make_postprocessor(tmp_path, []),
                http_client=FakeHttp(histories=[{}]),
                output_dir=tmp_path,
                poll_interval=0,
                timeout_seconds=0,
            )
        )


@pytest.mark.skipif(video is None, reason="video executor not implemented")
def test_running_cancellation_interrupts_only_its_submitted_prompt(tmp_path):
    postprocess_calls = []
    http = FakeHttp(histories=[{}])

    with pytest.raises(video.VideoCancelled, match="cancelled") as cancelled:
        run(
            video.execute_video_job(
                str(uuid.uuid4()),
                {"prompt": "waves", "preset": "fast", "seed": 1},
                SequencedKV(
                    [{"status": "running"}, {"status": "cancel_requested"}]
                ),
                make_postprocessor(tmp_path, postprocess_calls),
                http_client=http,
                output_dir=tmp_path,
                poll_interval=0,
            )
        )

    assert cancelled.value.prompt_id == "prompt-123"
    assert http.interrupts == [{"prompt_id": "prompt-123"}]
    assert postprocess_calls == []


@pytest.mark.skipif(video is None, reason="video executor not implemented")
def test_cancellation_race_after_history_never_runs_provenance(tmp_path):
    (tmp_path / "raw.mp4").write_bytes(b"raw")
    postprocess_calls = []
    http = FakeHttp(histories=[complete_history(output_descriptor())])

    with pytest.raises(video.VideoCancelled):
        run(
            video.execute_video_job(
                str(uuid.uuid4()),
                {"prompt": "waves", "preset": "fast", "seed": 1},
                SequencedKV(
                    [
                        {"status": "running"},
                        {"status": "running"},
                        {"status": "cancel_requested"},
                    ]
                ),
                make_postprocessor(tmp_path, postprocess_calls),
                http_client=http,
                output_dir=tmp_path,
                poll_interval=0,
            )
        )

    assert http.interrupts == [{"prompt_id": "prompt-123"}]
    assert postprocess_calls == []


@pytest.mark.skipif(video is None, reason="video executor not implemented")
def test_cancelled_before_submission_never_interrupts_unowned_work(tmp_path):
    http = FakeHttp()

    with pytest.raises(video.VideoCancelled) as cancelled:
        run(
            video.execute_video_job(
                str(uuid.uuid4()),
                {"prompt": "waves", "preset": "fast", "seed": 1},
                SequencedKV([{"status": "cancel_requested"}]),
                make_postprocessor(tmp_path, []),
                http_client=http,
                output_dir=tmp_path,
                poll_interval=0,
            )
        )

    assert cancelled.value.prompt_id is None
    assert http.submitted == []
    assert http.interrupts == []


def make_job(job_id, *, job_type="video", status="queued"):
    return {
        "id": job_id,
        "type": job_type,
        "status": status,
        "params": {"prompt": "waves", "preset": "fast", "seed": 1},
        "result": None,
        "error": None,
        "created_at": "2026-08-02T00:00:00",
        "updated_at": "2026-08-02T00:00:00",
        "lease_id": None,
        "fencing_token": None,
    }


class FakeWorkerKV:
    def __init__(self, job, *, conflict_once=False, fail_terminal=False):
        self.job = job.copy()
        self.revision = 1
        self.conflict_once = conflict_once
        self.fail_terminal = fail_terminal
        self.updates = []

    async def get(self, _key):
        return SimpleNamespace(
            value=json.dumps(self.job).encode(), revision=self.revision
        )

    async def update(self, _key, value, last):
        assert last == self.revision
        candidate = json.loads(value.decode())
        if self.conflict_once:
            self.conflict_once = False
            self.revision += 1
            raise worker.KeyWrongLastSequenceError
        if self.fail_terminal and candidate["status"] in {"done", "error", "cancelled"}:
            raise RuntimeError("terminal store unavailable")
        self.job = candidate
        self.revision += 1
        self.updates.append(candidate.copy())
        return self.revision


class FakeWorkerHttp:
    def __init__(
        self,
        *,
        release_error=False,
        release_payload=None,
        heartbeat_payload=None,
        heartbeat_status=200,
        heartbeat_error=None,
    ):
        self.acquires = []
        self.releases = []
        self.heartbeats = []
        self.lease_statuses = []
        self.requested_urls = []
        self.release_error = release_error
        self.release_payload = (
            {"released": True} if release_payload is None else release_payload
        )
        self.heartbeat_payload = (
            {"valid": True} if heartbeat_payload is None else heartbeat_payload
        )
        self.heartbeat_status = heartbeat_status
        self.heartbeat_error = heartbeat_error

    def post(self, url, **kwargs):
        self.requested_urls.append(url)
        if url.endswith("/acquire"):
            self.acquires.append(kwargs["json"])
            return FakeResponse({"lease_id": "lease-1", "fencing_token": 7})
        if url.endswith("/release"):
            self.releases.append(kwargs["json"])
            if self.release_error:
                raise RuntimeError("release unavailable")
            return FakeResponse(self.release_payload)
        if url.endswith("/heartbeat"):
            self.heartbeats.append(kwargs["json"])
            if self.heartbeat_error:
                raise self.heartbeat_error
            return FakeResponse(
                self.heartbeat_payload, status_code=self.heartbeat_status
            )
        if url.endswith("/lease-status"):
            self.lease_statuses.append(kwargs["json"])
            if self.heartbeat_error:
                raise self.heartbeat_error
            return FakeResponse(
                self.heartbeat_payload, status_code=self.heartbeat_status
            )
        raise AssertionError(f"unexpected POST {url}")


def make_state(kv):
    state = worker.WorkerState()
    state.kv = kv
    return state


def test_queued_cancelled_job_skips_gpu_acquisition(monkeypatch):
    job_id = str(uuid.uuid4())
    kv = FakeWorkerKV(make_job(job_id, status="cancelled"))
    http = FakeWorkerHttp()
    monkeypatch.setattr(worker, "requests", http)

    durable = run(worker.process_job(make_state(kv), job_id))

    assert durable is True
    assert http.acquires == []
    assert kv.updates == []


def test_redelivered_running_job_does_not_acquire_execute_or_ack(monkeypatch):
    job_id = str(uuid.uuid4())
    job = make_job(job_id, status="running")
    job["attempt_id"] = str(uuid.uuid4())
    kv = FakeWorkerKV(job)
    http = FakeWorkerHttp()
    executions = []
    monkeypatch.setattr(worker, "requests", http)

    async def execute(*_args, **_kwargs):
        executions.append(True)

    monkeypatch.setattr(worker, "execute_video_job", execute)

    durable = run(worker.process_job(make_state(kv), job_id))

    assert durable is False
    assert kv.job == job
    assert http.acquires == []
    assert executions == []


@pytest.mark.parametrize(
    ("heartbeat_payload", "expected_durable", "expected_status"),
    [
        ({"valid": True}, False, "running"),
        ({"valid": False}, True, "error"),
        ({"valid": False, "extra": True}, False, "running"),
    ],
)
def test_redelivered_running_job_recovers_only_a_proven_invalid_lease(
    monkeypatch, heartbeat_payload, expected_durable, expected_status
):
    job_id = str(uuid.uuid4())
    job = make_job(job_id, status="running")
    job.update(
        {
            "attempt_id": str(uuid.uuid4()),
            "lease_id": "recorded-lease",
            "fencing_token": 44,
        }
    )
    kv = FakeWorkerKV(job)
    http = FakeWorkerHttp(heartbeat_payload=heartbeat_payload)
    executions = []
    monkeypatch.setattr(worker, "requests", http)

    async def execute(*_args, **_kwargs):
        executions.append(True)

    monkeypatch.setattr(worker, "execute_video_job", execute)

    durable = run(worker.process_job(make_state(kv), job_id))

    assert durable is expected_durable
    assert kv.job["status"] == expected_status
    if expected_status == "error":
        assert kv.job["error"] == "worker execution interrupted"
        assert kv.job["result"] is None
    assert http.lease_statuses == [{"lease_id": "recorded-lease"}]
    assert http.heartbeats == []
    assert any(url.endswith("/internal/gpu/lease-status") for url in http.requested_urls)
    assert http.acquires == []
    assert executions == []


def test_queued_to_running_claim_records_a_unique_attempt_id(monkeypatch):
    job_id = str(uuid.uuid4())
    kv = FakeWorkerKV(make_job(job_id))
    http = FakeWorkerHttp()
    monkeypatch.setattr(worker, "requests", http)

    async def execute(*_args, **_kwargs):
        return {"files": ["final.mp4"]}

    monkeypatch.setattr(worker, "execute_video_job", execute)

    assert run(worker.process_job(make_state(kv), job_id)) is True

    claim = kv.updates[0]
    assert claim["status"] == "running"
    attempt_id = claim["attempt_id"]
    assert str(uuid.UUID(attempt_id)) == attempt_id
    assert uuid.UUID(attempt_id).version == 4


def test_heartbeat_stops_immediately_when_event_is_set(monkeypatch):
    state = make_state(None)
    stop = asyncio.Event()
    stop.set()
    http = FakeWorkerHttp()
    monkeypatch.setattr(worker, "requests", http)

    lost = asyncio.Event()

    run(
        asyncio.wait_for(
            worker.heartbeat_loop(state, "lease-1", stop, lost), timeout=0.1
        )
    )

    assert http.heartbeats == []
    assert not lost.is_set()


@pytest.mark.parametrize(
    ("payload", "status_code", "error"),
    [
        ({"valid": False}, 200, None),
        ({"valid": True, "extra": True}, 200, None),
        ([], 200, None),
        ({"valid": True}, 503, None),
        (None, 200, RuntimeError("credentialed URL must be redacted")),
    ],
)
def test_invalid_heartbeat_sets_lease_lost_and_stops(
    monkeypatch, payload, status_code, error
):
    state = make_state(None)
    stop = asyncio.Event()
    lost = asyncio.Event()
    http = FakeWorkerHttp(
        heartbeat_payload=payload,
        heartbeat_status=status_code,
        heartbeat_error=error,
    )
    monkeypatch.setattr(worker, "requests", http)

    run(
        asyncio.wait_for(
            worker.heartbeat_loop(state, "lease-1", stop, lost, interval=0),
            timeout=0.1,
        )
    )

    assert lost.is_set()
    assert len(http.heartbeats) == 1


@pytest.mark.parametrize("outcome", ["success", "error", "cancel", "provenance"])
def test_every_post_acquire_outcome_releases_exactly_once(monkeypatch, outcome):
    job_id = str(uuid.uuid4())
    kv = FakeWorkerKV(make_job(job_id))
    http = FakeWorkerHttp()
    monkeypatch.setattr(worker, "requests", http)

    async def execute(*_args, **_kwargs):
        if outcome == "error":
            raise RuntimeError("execution exploded")
        if outcome == "cancel":
            raise worker.VideoCancelled("cancelled", prompt_id="prompt-123")
        if outcome == "provenance":
            raise worker.VideoExecutionError("provenance verification failed")
        return {"files": ["final.mp4"], "workflow": "fixed", "seed": 1}

    monkeypatch.setattr(worker, "execute_video_job", execute)

    durable = run(worker.process_job(make_state(kv), job_id))

    assert durable is True
    assert len(http.acquires) == 1
    assert http.acquires[0]["lane"] == "IMAGEGEN"
    assert len(http.releases) == 1
    expected = "done" if outcome == "success" else (
        "cancelled" if outcome == "cancel" else "error"
    )
    assert kv.job["status"] == expected
    if outcome != "success":
        assert not kv.job.get("result")


def test_release_failure_does_not_erase_a_durable_terminal_status(monkeypatch):
    job_id = str(uuid.uuid4())
    kv = FakeWorkerKV(make_job(job_id))
    http = FakeWorkerHttp(release_error=True)
    monkeypatch.setattr(worker, "requests", http)

    async def execute(*_args, **_kwargs):
        return {"files": ["final.mp4"], "workflow": "fixed", "seed": 1}

    monkeypatch.setattr(worker, "execute_video_job", execute)

    durable = run(worker.process_job(make_state(kv), job_id))

    assert durable is True
    assert kv.job["status"] == "done"
    assert len(http.releases) == 1


def test_http_exception_details_are_not_persisted_or_logged(monkeypatch, caplog):
    sentinel = "/run/secrets/c2pa/private.pem https://user:pass@example.invalid"
    job_id = str(uuid.uuid4())
    kv = FakeWorkerKV(make_job(job_id))

    class SecretHttp:
        def post(self, _url, **_kwargs):
            raise RuntimeError(sentinel)

    monkeypatch.setattr(worker, "requests", SecretHttp())

    durable = run(worker.process_job(make_state(kv), job_id))

    assert durable is True
    assert kv.job["status"] == "error"
    assert kv.job["error"] == "GPU acquire request failed"
    assert sentinel not in json.dumps(kv.job)
    assert sentinel not in caplog.text
    assert "/run/secrets" not in caplog.text
    assert "user:pass" not in caplog.text


def test_cancellation_during_acquire_releases_late_grant_and_terminalizes(
    monkeypatch
):
    job_id = str(uuid.uuid4())
    kv = FakeWorkerKV(make_job(job_id))
    acquire_started = threading.Event()

    class SlowAcquireHttp(FakeWorkerHttp):
        def post(self, url, **kwargs):
            if url.endswith("/acquire"):
                self.requested_urls.append(url)
                self.acquires.append(kwargs["json"])
                acquire_started.set()
                time.sleep(0.05)
                return FakeResponse(
                    {"lease_id": "late-lease", "fencing_token": 91}
                )
            return super().post(url, **kwargs)

    http = SlowAcquireHttp()
    monkeypatch.setattr(worker, "requests", http)

    async def scenario():
        processing = asyncio.create_task(worker.process_job(make_state(kv), job_id))
        started = await asyncio.to_thread(acquire_started.wait, 0.2)
        assert started
        processing.cancel()
        with pytest.raises(asyncio.CancelledError):
            await processing
        return await worker.process_job(make_state(kv), job_id)

    redelivery_durable = run(scenario())

    assert redelivery_durable is True
    assert kv.job["status"] == "error"
    assert kv.job["error"] == "worker execution interrupted"
    assert kv.job["result"] is None
    assert http.acquires == [
        {"lane": "IMAGEGEN", "holder": job_id, "ttl": 900}
    ]
    assert http.releases == [
        {"lease_id": "late-lease", "fencing_token": 91}
    ]


def test_cancellation_during_acquire_without_a_grant_terminalizes_without_release(
    monkeypatch
):
    job_id = str(uuid.uuid4())
    kv = FakeWorkerKV(make_job(job_id))
    acquire_started = threading.Event()

    class SlowInvalidAcquireHttp(FakeWorkerHttp):
        def post(self, url, **kwargs):
            if url.endswith("/acquire"):
                self.requested_urls.append(url)
                self.acquires.append(kwargs["json"])
                acquire_started.set()
                time.sleep(0.05)
                return FakeResponse({})
            return super().post(url, **kwargs)

    http = SlowInvalidAcquireHttp()
    monkeypatch.setattr(worker, "requests", http)

    async def scenario():
        processing = asyncio.create_task(worker.process_job(make_state(kv), job_id))
        assert await asyncio.to_thread(acquire_started.wait, 0.2)
        processing.cancel()
        with pytest.raises(asyncio.CancelledError):
            await processing
        return await worker.process_job(make_state(kv), job_id)

    assert run(scenario()) is True
    assert kv.job["status"] == "error"
    assert kv.job["error"] == "worker execution interrupted"
    assert http.releases == []
    assert len(http.acquires) == 1


@pytest.mark.parametrize(
    "release_payload",
    [
        {"released": False},
        {"released": 1},
        {},
        [],
        "malformed",
        ValueError("invalid JSON"),
    ],
)
def test_release_body_must_confirm_true_without_erasing_terminal_status(
    monkeypatch, caplog, release_payload
):
    job_id = str(uuid.uuid4())
    kv = FakeWorkerKV(make_job(job_id))
    http = FakeWorkerHttp(release_payload=release_payload)
    monkeypatch.setattr(worker, "requests", http)

    async def execute(*_args, **_kwargs):
        return {"files": ["final.mp4"], "workflow": "fixed", "seed": 1}

    monkeypatch.setattr(worker, "execute_video_job", execute)

    durable = run(worker.process_job(make_state(kv), job_id))

    assert durable is True
    assert kv.job["status"] == "done"
    assert len(http.releases) == 1
    assert "GPU release failed" in caplog.text
    assert "GPU lease released" not in caplog.text


def test_terminal_write_failure_is_not_acknowledgeable(monkeypatch):
    job_id = str(uuid.uuid4())
    kv = FakeWorkerKV(make_job(job_id), fail_terminal=True)
    http = FakeWorkerHttp()
    monkeypatch.setattr(worker, "requests", http)

    async def execute(*_args, **_kwargs):
        return {"files": ["final.mp4"], "workflow": "fixed", "seed": 1}

    monkeypatch.setattr(worker, "execute_video_job", execute)

    durable = run(worker.process_job(make_state(kv), job_id))

    assert durable is False
    assert len(http.releases) == 1
    assert kv.job["status"] == "running"


@pytest.mark.parametrize("cancel_source", ["executor", "heartbeat"])
def test_cancelled_error_still_attempts_one_release_then_propagates(
    monkeypatch, cancel_source
):
    job_id = str(uuid.uuid4())
    kv = FakeWorkerKV(make_job(job_id))
    http = FakeWorkerHttp()
    monkeypatch.setattr(worker, "requests", http)

    async def execute(*_args, **_kwargs):
        if cancel_source == "executor":
            raise asyncio.CancelledError
        await asyncio.sleep(0.01)
        return {"files": ["must-not-persist.mp4"]}

    async def heartbeat(_state, _lease_id, stop_event, _lost_event):
        if cancel_source == "heartbeat":
            await asyncio.sleep(0)
            raise asyncio.CancelledError
        await stop_event.wait()

    monkeypatch.setattr(worker, "execute_video_job", execute)
    monkeypatch.setattr(worker, "heartbeat_loop", heartbeat)

    with pytest.raises(asyncio.CancelledError):
        run(worker.process_job(make_state(kv), job_id))

    assert len(http.releases) == 1
    assert kv.job["status"] == "error"
    assert kv.job["error"] == "worker execution interrupted"
    assert kv.job["result"] is None


class CancellableVideoHttp(FakeWorkerHttp):
    def __init__(self):
        super().__init__()
        self.prompts = []
        self.interrupts = []

    def post(self, url, **kwargs):
        if url.endswith("/prompt"):
            self.prompts.append(kwargs["json"])
            return FakeResponse({"prompt_id": "owned-video-prompt"})
        if url.endswith("/interrupt"):
            self.interrupts.append(kwargs["json"])
            return FakeResponse({})
        return super().post(url, **kwargs)

    def get(self, url, **_kwargs):
        assert url.endswith("/history/owned-video-prompt")
        return FakeResponse(
            complete_history(
                output_descriptor(), prompt_id="owned-video-prompt"
            )
        )


@pytest.mark.parametrize(
    ("concurrent_cancel", "expected_status", "expected_error"),
    [
        (False, "error", "worker execution interrupted"),
        (True, "cancelled", None),
    ],
)
def test_external_cancellation_interrupts_owned_prompt_persists_terminal_and_redelivers(
    monkeypatch,
    tmp_path,
    concurrent_cancel,
    expected_status,
    expected_error,
):
    job_id = str(uuid.uuid4())
    job = make_job(job_id)
    kv = FakeWorkerKV(job)
    http = CancellableVideoHttp()
    (tmp_path / "raw.mp4").write_bytes(b"raw")
    postprocess_started = asyncio.Event()

    async def blocking_postprocessor(**_kwargs):
        postprocess_started.set()
        await asyncio.Event().wait()

    async def real_executor(job_id, params, kv, *, lease_lost_event):
        return await video.execute_video_job(
            job_id,
            params,
            kv,
            blocking_postprocessor,
            http_client=http,
            output_dir=tmp_path,
            poll_interval=0,
            lease_lost_event=lease_lost_event,
        )

    monkeypatch.setattr(worker, "requests", http)
    monkeypatch.setattr(worker, "execute_video_job", real_executor)

    async def scenario():
        processing = asyncio.create_task(worker.process_job(make_state(kv), job_id))
        await asyncio.wait_for(postprocess_started.wait(), timeout=0.2)
        if concurrent_cancel:
            kv.job["status"] = "cancel_requested"
            kv.revision += 1
        processing.cancel()
        with pytest.raises(asyncio.CancelledError):
            await processing
        return await worker.process_job(make_state(kv), job_id)

    redelivery_durable = run(scenario())

    assert redelivery_durable is True
    assert kv.job["status"] == expected_status
    assert kv.job["error"] == expected_error
    assert kv.job["result"] is None
    assert http.interrupts == [{"prompt_id": "owned-video-prompt"}]
    assert len(http.acquires) == 1
    assert len(http.releases) == 1


def test_terminal_update_never_overwrites_a_cancellation_race(monkeypatch):
    job_id = str(uuid.uuid4())
    kv = FakeWorkerKV(make_job(job_id))
    http = FakeWorkerHttp()
    monkeypatch.setattr(worker, "requests", http)

    async def execute(*_args, **_kwargs):
        kv.job["status"] = "cancel_requested"
        kv.revision += 1
        return {"files": ["final.mp4"], "workflow": "fixed", "seed": 1}

    monkeypatch.setattr(worker, "execute_video_job", execute)

    durable = run(worker.process_job(make_state(kv), job_id))

    assert durable is True
    assert kv.job["status"] == "cancelled"
    assert not kv.job.get("result")
    assert len(http.releases) == 1


def test_lease_loss_after_executor_completion_forces_terminal_error(monkeypatch):
    job_id = str(uuid.uuid4())
    kv = FakeWorkerKV(make_job(job_id))
    http = FakeWorkerHttp()
    monkeypatch.setattr(worker, "requests", http)

    async def execute(*_args, **_kwargs):
        return {"files": ["must-not-persist.mp4"]}

    async def heartbeat(_state, _lease_id, stop_event, lease_lost_event):
        await stop_event.wait()
        lease_lost_event.set()

    monkeypatch.setattr(worker, "execute_video_job", execute)
    monkeypatch.setattr(worker, "heartbeat_loop", heartbeat)

    durable = run(worker.process_job(make_state(kv), job_id))

    assert durable is True
    assert kv.job["status"] == "error"
    assert kv.job["error"] == "GPU lease was lost"
    assert kv.job["result"] is None
    assert len(http.releases) == 1


def test_running_transition_retries_a_revision_conflict(monkeypatch):
    job_id = str(uuid.uuid4())
    kv = FakeWorkerKV(make_job(job_id), conflict_once=True)
    http = FakeWorkerHttp()
    monkeypatch.setattr(worker, "requests", http)

    async def execute(*_args, **_kwargs):
        return {"files": ["final.mp4"], "workflow": "fixed", "seed": 1}

    monkeypatch.setattr(worker, "execute_video_job", execute)

    durable = run(worker.process_job(make_state(kv), job_id))

    assert durable is True
    assert kv.job["status"] == "done"
    assert len(http.releases) == 1


class TerminalRaceKV(FakeWorkerKV):
    def __init__(self, job, terminal_status):
        super().__init__(job)
        self.terminal_status = terminal_status
        self.raced = False

    async def get(self, key):
        if self.job["status"] == "running" and not self.raced:
            self.raced = True
            self.job["status"] = self.terminal_status
            self.job["result"] = (
                {"files": ["already-final.mp4"]}
                if self.terminal_status == "done"
                else None
            )
            self.job["error"] = (
                "already failed" if self.terminal_status == "error" else None
            )
            self.revision += 1
        return await super().get(key)


@pytest.mark.parametrize("terminal_status", ["done", "error"])
def test_terminal_race_after_acquire_preserves_record_without_duplicate_work(
    monkeypatch, terminal_status
):
    job_id = str(uuid.uuid4())
    kv = TerminalRaceKV(make_job(job_id), terminal_status)
    http = FakeWorkerHttp()
    executions = []
    heartbeat_starts = []
    memory_writes = []
    monkeypatch.setattr(worker, "requests", http)

    async def execute(*_args, **_kwargs):
        executions.append(True)
        return {"files": ["duplicate.mp4"]}

    monkeypatch.setattr(worker, "execute_video_job", execute)
    monkeypatch.setattr(
        worker,
        "heartbeat_loop",
        lambda *_args, **_kwargs: heartbeat_starts.append(True),
    )
    monkeypatch.setattr(
        worker,
        "post_memory_writeback",
        lambda *_args, **_kwargs: memory_writes.append(True),
    )

    durable = run(worker.process_job(make_state(kv), job_id))

    assert durable is True
    assert kv.job["status"] == terminal_status
    assert kv.job["result"] == (
        {"files": ["already-final.mp4"]} if terminal_status == "done" else None
    )
    assert kv.job["error"] == (
        "already failed" if terminal_status == "error" else None
    )
    assert executions == []
    assert heartbeat_starts == []
    assert memory_writes == []
    assert http.heartbeats == []
    assert len(http.releases) == 1


class FakeMessage:
    def __init__(self, job_id):
        self.data = job_id.encode()
        self.acks = 0

    async def ack(self):
        self.acks += 1


class OneMessageSubscription:
    def __init__(self, message):
        self.message = message

    async def next_msg(self, timeout):
        assert timeout == 10
        return self.message


class FakeJetStream:
    def __init__(self, subscription):
        self.subscription = subscription

    async def subscribe(self, subject, durable):
        assert subject == "jobs.submit"
        assert durable == "job-worker"
        return self.subscription


@pytest.mark.parametrize(("durable", "expected_acks"), [(True, 1), (False, 0)])
def test_consumer_acks_if_and_only_if_terminal_status_is_durable(
    monkeypatch, durable, expected_acks
):
    state = make_state(None)
    message = FakeMessage(str(uuid.uuid4()))
    state.js = FakeJetStream(OneMessageSubscription(message))

    async def process(_state, _job_id):
        state.running = False
        return durable

    monkeypatch.setattr(worker, "process_job", process)

    run(worker.consume_jobs(state))

    assert message.acks == expected_acks


class ImageLifecycleHttp(FakeWorkerHttp):
    def __init__(self, prompt_payload=None):
        super().__init__()
        self.prompts = []
        self.prompt_payload = (
            {"prompt_id": "image-prompt-1"}
            if prompt_payload is None
            else prompt_payload
        )

    def post(self, url, **kwargs):
        if url.endswith("/prompt"):
            self.prompts.append(kwargs["json"])
            return FakeResponse(self.prompt_payload)
        return super().post(url, **kwargs)

    def get(self, url, **_kwargs):
        assert url.endswith("/history/image-prompt-1")
        return FakeResponse(
            {
                "image-prompt-1": {
                    "outputs": {
                        "9": {
                            "images": [
                                {
                                    "filename": "still image.png",
                                    "subfolder": "renders",
                                    "type": "output",
                                }
                            ]
                        }
                    }
                }
            }
        )


def test_image_rejection_returns_bounded_node_error_detail(monkeypatch, tmp_path):
    detail = "bad sampler " + "x" * 600
    http = ImageLifecycleHttp({"node_errors": {"3": detail}})
    (tmp_path / "sd15_txt2img.json").write_text(
        json.dumps(
            {
                "2": {"inputs": {"text": "placeholder"}},
                "5": {"inputs": {"seed": 0}},
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(worker, "requests", http)
    monkeypatch.setattr(worker, "WORKFLOWS_DIR", tmp_path)

    result = run(
        worker.process_image_job(
            make_state(None),
            str(uuid.uuid4()),
            {
                "prompt": "a still lake",
                "workflow": "sd15_txt2img.json",
                "seed": 17,
            },
            "lease-1",
        )
    )

    assert "bad sampler" in result["error"]
    assert len(result["error"]) == 500


def test_image_job_retains_result_contract_and_prompt_heartbeat_cleanup(
    monkeypatch, tmp_path
):
    job_id = str(uuid.uuid4())
    job = make_job(job_id, job_type="image")
    job["params"] = {
        "prompt": "a still lake",
        "workflow": "sd15_txt2img.json",
        "seed": 17,
    }
    kv = FakeWorkerKV(job)
    http = ImageLifecycleHttp()
    workflow = {
        "2": {"inputs": {"text": "placeholder"}},
        "5": {"inputs": {"seed": 0}},
    }
    (tmp_path / "sd15_txt2img.json").write_text(
        json.dumps(workflow), encoding="utf-8"
    )
    monkeypatch.setattr(worker, "requests", http)
    monkeypatch.setattr(worker, "WORKFLOWS_DIR", tmp_path)
    host_output_root = tmp_path / "host-output"
    monkeypatch.setattr(worker, "COMFY_OUTPUT_HOST_DIR", str(host_output_root))

    durable = run(
        asyncio.wait_for(worker.process_job(make_state(kv), job_id), timeout=0.2)
    )

    assert durable is True
    assert kv.job["status"] == "done"
    assert kv.job["result"] == {
        "prompt_id": "image-prompt-1",
        "workflow": "sd15_txt2img.json",
        "seed": 17,
        "files": ["still image.png"],
        "host_paths": [str(host_output_root / "renders" / "still image.png")],
        "view_urls": [
            "http://127.0.0.1:8001/v1/images/view?filename=still image.png&subfolder=renders&type=output"
        ],
    }
    assert http.prompts[0]["prompt"]["2"]["inputs"]["text"] == "a still lake"
    assert http.prompts[0]["prompt"]["5"]["inputs"]["seed"] == 17
    assert http.heartbeats == []
    assert len(http.releases) == 1


class SlowImageLifecycleHttp(ImageLifecycleHttp):
    def post(self, url, **kwargs):
        if url.endswith("/prompt"):
            time.sleep(0.05)
        return super().post(url, **kwargs)


def test_image_sync_http_allows_lease_heartbeat_progress(monkeypatch, tmp_path):
    job_id = str(uuid.uuid4())
    job = make_job(job_id, job_type="image")
    job["params"] = {
        "prompt": "a still lake",
        "workflow": "sd15_txt2img.json",
        "seed": 17,
    }
    kv = FakeWorkerKV(job)
    http = SlowImageLifecycleHttp()
    (tmp_path / "sd15_txt2img.json").write_text(
        json.dumps(
            {
                "2": {"inputs": {"text": "placeholder"}},
                "5": {"inputs": {"seed": 0}},
            }
        ),
        encoding="utf-8",
    )
    original_heartbeat = worker.heartbeat_loop

    async def fast_heartbeat(state, lease_id, stop_event, lost_event):
        return await original_heartbeat(
            state, lease_id, stop_event, lost_event, interval=0.005
        )

    monkeypatch.setattr(worker, "requests", http)
    monkeypatch.setattr(worker, "WORKFLOWS_DIR", tmp_path)
    monkeypatch.setattr(worker, "heartbeat_loop", fast_heartbeat)

    assert run(worker.process_job(make_state(kv), job_id)) is True

    assert kv.job["status"] == "done"
    assert len(http.heartbeats) >= 2
    assert len(http.releases) == 1


def test_image_aborts_and_interrupts_when_lease_is_lost(monkeypatch, tmp_path):
    job_id = str(uuid.uuid4())
    lost = asyncio.Event()
    job = make_job(job_id, job_type="image")
    job["params"] = {
        "prompt": "a still lake",
        "workflow": "sd15_txt2img.json",
        "seed": 17,
    }
    (tmp_path / "sd15_txt2img.json").write_text(
        json.dumps(
            {
                "2": {"inputs": {"text": "placeholder"}},
                "5": {"inputs": {"seed": 0}},
            }
        ),
        encoding="utf-8",
    )

    class LoseOnHistoryHttp(ImageLifecycleHttp):
        def get(self, url, **kwargs):
            response = super().get(url, **kwargs)
            lost.set()
            return response

        def post(self, url, **kwargs):
            if url.endswith("/interrupt"):
                self.interrupts = getattr(self, "interrupts", 0) + 1
                return FakeResponse({})
            return super().post(url, **kwargs)

    http = LoseOnHistoryHttp()
    monkeypatch.setattr(worker, "requests", http)
    monkeypatch.setattr(worker, "WORKFLOWS_DIR", tmp_path)

    result = run(
        worker.process_image_job(
            make_state(FakeWorkerKV(job)),
            job_id,
            job["params"],
            "lease-1",
            lease_lost_event=lost,
        )
    )

    assert result == {"error": "GPU lease was lost"}
    assert http.interrupts == 1
