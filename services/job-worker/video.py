"""Safe ComfyUI text-to-video execution behind fixed local presets."""

from __future__ import annotations

import asyncio
import inspect
import json
import os
import time
import uuid
from pathlib import Path, PurePosixPath
from typing import Any, Awaitable, Callable
from urllib.parse import urlsplit

import requests

from video_presets import VideoPreset, build_workflow, get_preset


COMFY_URL = os.getenv("COMFY_URL", "http://localhost:8188")
VIDEO_DOWNLOAD_BASE_URL = os.getenv(
    "VIDEO_DOWNLOAD_BASE_URL", "http://127.0.0.1:8001"
)
COMFY_OUTPUT_DIR = Path(os.getenv("COMFY_OUTPUT_DIR", "/raw-video"))
COMFY_STAGING_SUBFOLDER = os.getenv("COMFY_STAGING_SUBFOLDER", "")
VERIFIED_VIDEO_DIR = Path(os.getenv("VERIFIED_VIDEO_DIR", "/verified-video"))
HOST_OUTPUT_PREFIX = os.getenv(
    "VERIFIED_VIDEO_HOST_PREFIX", "data/video/verified"
)
KNOWN_NONTERMINAL_STATUS_STRINGS = {"pending", "queued", "running"}


class VideoExecutionError(RuntimeError):
    """A video job failed without exposing a raw, unsigned artifact."""


class VideoCancelled(RuntimeError):
    """A video job was cancelled, optionally after owning a ComfyUI prompt."""

    def __init__(self, message: str = "video job cancelled", *, prompt_id=None):
        super().__init__(message)
        self.prompt_id = prompt_id


class VideoProvenanceUnavailable(VideoExecutionError):
    """The Task 4 provenance implementation is not installed yet."""


def _sync_request_json(http_client: Any, method: str, url: str, kwargs: dict) -> dict:
    response = getattr(http_client, method)(url, **kwargs)
    response.raise_for_status()
    payload = response.json()
    if not isinstance(payload, dict):
        raise ValueError("response is not an object")
    return payload


async def _request_json(
    http_client: Any,
    method: str,
    url: str,
    *,
    failure: str,
    **kwargs,
) -> dict:
    try:
        return await asyncio.to_thread(
            _sync_request_json, http_client, method, url, kwargs
        )
    except ValueError as exc:
        raise VideoExecutionError(f"{failure}: malformed response") from exc
    except Exception as exc:
        raise VideoExecutionError(failure) from exc


def _contains_ambiguous_path_characters(value: str) -> bool:
    return (
        "\\" in value
        or ":" in value
        or any(ord(character) < 32 or ord(character) == 127 for character in value)
    )


async def _current_status(kv: Any, job_id: str) -> str:
    try:
        entry = await kv.get(job_id)
        payload = json.loads(entry.value.decode())
        status = payload.get("status")
    except Exception as exc:
        raise VideoExecutionError("job cancellation state is unavailable") from exc
    if not isinstance(status, str):
        raise VideoExecutionError("current cancellation state is malformed")
    return status


def _ensure_output_path(root: Path, subfolder: str, filename: str) -> Path:
    if not isinstance(filename, str) or not filename:
        raise VideoExecutionError("ComfyUI output is malformed")
    if not isinstance(subfolder, str):
        raise VideoExecutionError("ComfyUI output is malformed")
    if _contains_ambiguous_path_characters(filename) or (
        subfolder and _contains_ambiguous_path_characters(subfolder)
    ):
        raise VideoExecutionError("ComfyUI output path contains unsafe characters")

    filename_path = Path(filename)
    subfolder_path = Path(subfolder)
    if (
        filename_path.is_absolute()
        or subfolder_path.is_absolute()
        or filename_path.name != filename
        or ".." in subfolder_path.parts
        or any(part in {"", "."} for part in subfolder_path.parts)
    ):
        raise VideoExecutionError("ComfyUI output path escapes the configured root")

    resolved_root = root.resolve()
    try:
        candidate = (resolved_root / subfolder_path / filename_path).resolve(strict=True)
        candidate.relative_to(resolved_root)
    except (OSError, ValueError) as exc:
        raise VideoExecutionError(
            "ComfyUI output path is missing or escapes the configured root"
        ) from exc
    if not candidate.is_file():
        raise VideoExecutionError("ComfyUI output path is not a regular file")
    return candidate


def _extract_output(
    record: Any,
    output_root: Path,
    staging_subfolder: str = "",
) -> tuple[dict, Path]:
    if not isinstance(record, dict):
        raise VideoExecutionError("ComfyUI history is malformed")
    status = record.get("status")
    if not isinstance(status, dict):
        raise VideoExecutionError("ComfyUI history status is malformed")
    if status.get("status_str") == "error":
        raise VideoExecutionError("ComfyUI execution failed with node errors")
    if status.get("status_str") != "success" or status.get("completed") is not True:
        raise VideoExecutionError("ComfyUI history status is malformed")

    outputs = record.get("outputs")
    if not isinstance(outputs, dict):
        raise VideoExecutionError("ComfyUI history outputs are malformed")

    descriptors = []
    for node_output in outputs.values():
        if not isinstance(node_output, dict):
            raise VideoExecutionError("ComfyUI history output node is malformed")
        for key in ("videos", "gifs", "images"):
            if key not in node_output:
                continue
            values = node_output[key]
            if not isinstance(values, list):
                raise VideoExecutionError("ComfyUI history output list is malformed")
            descriptors.extend(values)

    if not descriptors:
        raise VideoExecutionError("ComfyUI must return exactly one MP4 output")
    if any(not isinstance(item, dict) for item in descriptors):
        raise VideoExecutionError("ComfyUI history output descriptor is malformed")
    if len(descriptors) != 1:
        raise VideoExecutionError("ComfyUI must return exactly one MP4 output")

    descriptor = descriptors[0]
    filename = descriptor.get("filename")
    if not isinstance(filename, str) or Path(filename).suffix.lower() != ".mp4":
        raise VideoExecutionError("ComfyUI output must be an MP4")
    if descriptor.get("type") != "output":
        raise VideoExecutionError("ComfyUI MP4 must have output type")
    reported_subfolder = descriptor.get("subfolder", "")
    if staging_subfolder:
        if reported_subfolder != staging_subfolder:
            raise VideoExecutionError("ComfyUI output is outside video staging")
        reported_subfolder = ""
    path = _ensure_output_path(output_root, reported_subfolder, filename)
    return descriptor, path


async def _default_postprocessor(**kwargs) -> dict:
    """Load Task 4's provenance boundary lazily and otherwise fail closed."""

    try:
        from safety.video_provenance import process_video
    except (ImportError, ModuleNotFoundError) as exc:
        raise VideoProvenanceUnavailable(
            "video provenance postprocessor is unavailable; refusing raw output"
        ) from exc
    return await process_video(**kwargs)


async def _run_postprocessor(postprocessor: Callable[..., Any], **kwargs) -> dict:
    try:
        is_async = inspect.iscoroutinefunction(postprocessor) or inspect.iscoroutinefunction(
            getattr(postprocessor, "__call__", None)
        )
        if is_async:
            result = await postprocessor(**kwargs)
        else:
            result = await asyncio.to_thread(postprocessor, **kwargs)
        if inspect.isawaitable(result):
            result = await result
    except VideoProvenanceUnavailable:
        raise
    except Exception as exc:
        if getattr(exc, "is_abort", False):
            raise
        raise VideoExecutionError("video provenance processing failed") from exc
    if not isinstance(result, dict):
        raise VideoExecutionError("video provenance postprocessor returned malformed data")
    return result


def _sync_interrupt(http_client: Any, prompt_id: str) -> None:
    response = http_client.post(
        f"{COMFY_URL}/interrupt",
        json={"prompt_id": prompt_id},
        timeout=10,
    )
    response.raise_for_status()


async def _interrupt_owned_prompt(http_client: Any, prompt_id: str) -> None:
    try:
        await asyncio.to_thread(_sync_interrupt, http_client, prompt_id)
    except Exception as exc:
        raise VideoExecutionError(
            "ComfyUI interrupt failed for the owned prompt"
        ) from exc


async def _check_abort(
    kv: Any,
    job_id: str,
    lease_lost_event: asyncio.Event | None,
    interrupt_owned: Callable[[], Awaitable[None]] | None,
    prompt_id: str | None = None,
) -> None:
    if lease_lost_event is not None and lease_lost_event.is_set():
        if interrupt_owned is not None:
            await interrupt_owned()
        raise VideoExecutionError("GPU lease was lost")
    if await _current_status(kv, job_id) in {"cancel_requested", "cancelled"}:
        if interrupt_owned is not None:
            await interrupt_owned()
        raise VideoCancelled(prompt_id=prompt_id)


def _final_result(
    *,
    job_id: str,
    preset_name: str,
    preset: VideoPreset,
    seed: int,
    processed: dict,
    verified_root: Path,
    public_url: str,
    host_output_prefix: str,
) -> dict:
    final_path_value = processed.get("path")
    if not isinstance(final_path_value, (str, Path)):
        raise VideoExecutionError("video provenance postprocessor returned no final path")
    final_path = Path(final_path_value)
    resolved_root = verified_root.resolve()
    try:
        resolved_final = final_path.resolve(strict=True)
        relative = resolved_final.relative_to(resolved_root)
    except (OSError, ValueError) as exc:
        raise VideoExecutionError("final video path escapes the configured root") from exc
    if not resolved_final.is_file() or resolved_final.suffix.lower() != ".mp4":
        raise VideoExecutionError("final video must be a regular MP4 file")
    if any(
        part in {"", ".", ".."} or _contains_ambiguous_path_characters(part)
        for part in relative.parts
    ):
        raise VideoExecutionError("final video path contains unsafe components")

    try:
        parsed_job_id = uuid.UUID(job_id)
    except (AttributeError, TypeError, ValueError) as exc:
        raise VideoExecutionError("video job id is not a canonical UUID4") from exc
    canonical_job_id = str(parsed_job_id)
    if parsed_job_id.version != 4 or canonical_job_id != job_id:
        raise VideoExecutionError("video job id is not a canonical UUID4")
    expected_basename = f"aios_video_{canonical_job_id}.mp4"
    if resolved_final.name != expected_basename:
        raise VideoExecutionError(
            f"final video must use canonical final filename {expected_basename}"
        )

    provenance = processed.get("provenance")
    if provenance != {
        "embedded": True,
        "verified": True,
        "manifest_label": "ai-os.local.video",
    }:
        raise VideoExecutionError("video provenance verification was not confirmed")
    digest = processed.get("sha256")
    if not isinstance(digest, str) or len(digest) != 64 or any(
        character not in "0123456789abcdef" for character in digest
    ):
        raise VideoExecutionError("video provenance digest was not confirmed")

    parsed_public_url = urlsplit(public_url)
    hostname = parsed_public_url.hostname
    if (
        parsed_public_url.scheme not in {"http", "https"}
        or hostname not in {"127.0.0.1", "::1", "localhost"}
        or parsed_public_url.username is not None
        or parsed_public_url.password is not None
        or parsed_public_url.query
        or parsed_public_url.fragment
    ):
        raise VideoExecutionError("video download URL must use localhost")

    host_prefix = PurePosixPath(host_output_prefix)
    if (
        not host_output_prefix
        or host_prefix.is_absolute()
        or ".." in host_prefix.parts
        or _contains_ambiguous_path_characters(host_output_prefix)
    ):
        raise VideoExecutionError("host output prefix must be a safe relative path")

    relative_posix = PurePosixPath(*relative.parts)
    if relative_posix.parts != (expected_basename,):
        raise VideoExecutionError("final video must be directly beneath verified root")
    host_path = str(host_prefix / relative_posix)
    return {
        "preset": preset_name,
        "workflow": preset.workflow,
        "model": preset.model,
        "seed": seed,
        "width": preset.width,
        "height": preset.height,
        "frames": preset.frames,
        "fps": preset.fps,
        "duration_seconds": preset.frames / preset.fps,
        "files": [relative_posix.name],
        "host_paths": [host_path],
        "view_urls": [f"{public_url.rstrip('/')}/v1/jobs/{job_id}/video"],
        "sha256": digest,
        "provenance": provenance,
    }


async def execute_video_job(
    job_id: str,
    params: dict,
    kv: Any,
    postprocessor: Callable[..., Awaitable[dict] | dict] | None = None,
    *,
    http_client: Any = requests,
    output_dir: str | Path = COMFY_OUTPUT_DIR,
    public_url: str = VIDEO_DOWNLOAD_BASE_URL,
    host_output_prefix: str = HOST_OUTPUT_PREFIX,
    verified_dir: str | Path | None = None,
    staging_subfolder: str = COMFY_STAGING_SUBFOLDER,
    poll_interval: float = 2.0,
    timeout_seconds: float | None = None,
    lease_lost_event: asyncio.Event | None = None,
) -> dict:
    """Submit one fixed Wan graph and publish only a verified final artifact."""

    try:
        preset_name = params["preset"]
        prompt = params["prompt"]
        seed = params["seed"]
        preset = get_preset(preset_name)
        graph = build_workflow(preset_name, prompt, seed, job_id)
    except (KeyError, TypeError, ValueError) as exc:
        raise VideoExecutionError("invalid video parameters or preset workflow") from exc

    await _check_abort(kv, job_id, lease_lost_event, None)

    submission = await _request_json(
        http_client,
        "post",
        f"{COMFY_URL}/prompt",
        failure="ComfyUI prompt submission failed",
        json={"prompt": graph, "client_id": str(uuid.uuid4())},
        timeout=30,
    )
    if submission.get("node_errors"):
        raise VideoExecutionError("ComfyUI rejected workflow with node errors")
    prompt_id = submission.get("prompt_id")
    if not isinstance(prompt_id, str) or not prompt_id:
        raise VideoExecutionError("ComfyUI /prompt response is missing prompt_id")

    interrupt_task = None

    async def interrupt_once() -> None:
        nonlocal interrupt_task
        if interrupt_task is None:
            interrupt_task = asyncio.create_task(
                _interrupt_owned_prompt(http_client, prompt_id)
            )
        try:
            await asyncio.shield(interrupt_task)
        except asyncio.CancelledError:
            await interrupt_task
            raise

    async def poll_owned_prompt() -> dict:
        output_root = Path(output_dir)
        deadline = time.monotonic() + (
            preset.timeout_seconds if timeout_seconds is None else timeout_seconds
        )
        while time.monotonic() < deadline:
            await _check_abort(
                kv,
                job_id,
                lease_lost_event,
                interrupt_once,
                prompt_id,
            )
            history = await _request_json(
                http_client,
                "get",
                f"{COMFY_URL}/history/{prompt_id}",
                failure="ComfyUI history request failed",
                timeout=10,
            )
            if prompt_id in history:
                record = history[prompt_id]
                if isinstance(record, dict):
                    record_status = record.get("status")
                    if (
                        isinstance(record_status, dict)
                        and record_status.get("status_str")
                        in KNOWN_NONTERMINAL_STATUS_STRINGS
                        and record_status.get("completed") is False
                    ):
                        await asyncio.sleep(poll_interval)
                        continue
                _descriptor, source_path = _extract_output(
                    record,
                    output_root,
                    staging_subfolder,
                )
                await _check_abort(
                    kv,
                    job_id,
                    lease_lost_event,
                    interrupt_once,
                    prompt_id,
                )
                resolved_verified_dir = Path(
                    output_dir
                    if verified_dir is None and postprocessor is not None
                    else (verified_dir or VERIFIED_VIDEO_DIR)
                )
                async def provenance_abort():
                    if lease_lost_event is not None and lease_lost_event.is_set():
                        return True
                    return await _current_status(kv, job_id) in {
                        "cancel_requested", "cancelled"
                    }
                try:
                    processed = await _run_postprocessor(
                        postprocessor or _default_postprocessor,
                        source_path=source_path,
                        raw_root=output_root,
                        verified_root=resolved_verified_dir,
                        job_id=job_id,
                        prompt_id=prompt_id,
                        prompt=prompt,
                        preset=preset_name,
                        model=preset.model,
                        workflow=preset.workflow,
                        seed=seed,
                        width=preset.width,
                        height=preset.height,
                        frames=preset.frames,
                        fps=preset.fps,
                        abort=provenance_abort,
                    )
                except Exception as exc:
                    if not getattr(exc, "is_abort", False):
                        raise
                    await interrupt_once()
                    if await _current_status(kv, job_id) in {
                        "cancel_requested", "cancelled"
                    }:
                        raise VideoCancelled(prompt_id=prompt_id) from None
                    raise VideoExecutionError("GPU lease was lost") from None
                await _check_abort(
                    kv,
                    job_id,
                    lease_lost_event,
                    interrupt_once,
                    prompt_id,
                )
                return _final_result(
                    job_id=job_id,
                    preset_name=preset_name,
                    preset=preset,
                    seed=seed,
                    processed=processed,
                    verified_root=resolved_verified_dir,
                    public_url=public_url,
                    host_output_prefix=host_output_prefix,
                )
            await asyncio.sleep(poll_interval)
        await interrupt_once()
        raise VideoExecutionError(
            "video generation timed out within the preset deadline"
        )

    try:
        return await poll_owned_prompt()
    except asyncio.CancelledError as cancellation:
        try:
            await interrupt_once()
        except asyncio.CancelledError:
            if interrupt_task is not None:
                try:
                    await asyncio.shield(interrupt_task)
                except BaseException:
                    pass
        except Exception:
            pass
        raise cancellation
