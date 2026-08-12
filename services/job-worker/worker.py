#!/usr/bin/env python
"""Job worker — consumes NATS JetStream jobs and executes them on a leased GPU."""
import asyncio
import json
import logging
import os
import random
import time
import uuid
from datetime import datetime
from pathlib import Path

import nats
import requests
from nats.js.errors import KeyWrongLastSequenceError

from video import VideoCancelled, VideoExecutionError, execute_video_job

# Set up logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger(__name__)

NATS_URL = os.getenv("NATS_URL", "nats://localhost:4222")
ORCH_INTERNAL_URL = os.getenv("ORCH_INTERNAL_URL", "http://localhost:8000")
COMFY_URL = os.getenv("COMFY_URL", "http://localhost:8188")
COMFY_PUBLIC_URL = os.getenv(
    "COMFY_PUBLIC_URL", "http://127.0.0.1:8001/v1/images"
)
# Same env var/default as orchestrator/tools/imagegen.py's synchronous image
# path, so both give callers a host-filesystem path under the same root.
COMFY_OUTPUT_HOST_DIR = os.getenv("COMFY_OUTPUT_HOST_DIR", "data/comfyui/ComfyUI/output")
WORKFLOWS_DIR = Path(os.getenv("WORKFLOWS_DIR", "/workflows"))

WORKFLOW_NODE_MAP = {
    "sd15_txt2img.json": {"positive_node": "2", "seed_node": "5", "seed_field": "seed"},
    "sdxl_txt2img.json": {"positive_node": "2", "seed_node": "5", "seed_field": "seed"},
    "flux_dev_txt2img.json": {"positive_node": "4", "seed_node": "6", "seed_field": "noise_seed"},
}


class WorkerState:
    """Shared state for the worker."""

    def __init__(self):
        self.nc = None
        self.js = None
        self.kv = None
        self.running = True


async def _http_request(method: str, url: str, **kwargs):
    """Run the blocking requests client without stalling lease heartbeats."""
    return await asyncio.to_thread(getattr(requests, method), url, **kwargs)


async def heartbeat_loop(
    state: WorkerState,
    lease_id: str,
    stop_event: asyncio.Event,
    lease_lost_event: asyncio.Event,
    interval: float = 5.0,
):
    """Send lease heartbeats until execution signals immediate shutdown."""
    while state.running and not stop_event.is_set():
        try:
            await asyncio.wait_for(stop_event.wait(), timeout=interval)
            break
        except asyncio.TimeoutError:
            pass
        try:
            resp = await _http_request(
                "post",
                f"{ORCH_INTERNAL_URL}/internal/gpu/heartbeat",
                json={"lease_id": lease_id},
                timeout=10,
            )
            payload = resp.json() if resp.status_code == 200 else None
            if resp.status_code != 200 or payload != {"valid": True}:
                logger.error("GPU lease heartbeat was rejected")
                lease_lost_event.set()
                break
        except Exception:
            logger.error("GPU lease heartbeat request failed")
            lease_lost_event.set()
            break


async def _interrupt_image_prompt(prompt_id: str) -> None:
    try:
        response = await _http_request(
            "post",
            f"{COMFY_URL}/interrupt",
            json={"prompt_id": prompt_id},
            timeout=10,
        )
        response.raise_for_status()
    except Exception:
        logger.error("ComfyUI interrupt failed for the owned image prompt")


async def _image_lease_is_lost(
    lease_lost_event: asyncio.Event | None,
    prompt_id: str | None = None,
) -> bool:
    if lease_lost_event is None or not lease_lost_event.is_set():
        return False
    if prompt_id is not None:
        await _interrupt_image_prompt(prompt_id)
    return True


async def process_image_job(
    state: WorkerState,
    job_id: str,
    params: dict,
    lease_id: str,
    lease_lost_event: asyncio.Event | None = None,
) -> dict:
    """Execute an image generation job via ComfyUI. Returns result dict."""
    prompt = params.get("prompt", "")
    workflow_name = params.get("workflow", "sd15_txt2img.json")
    seed = params.get("seed")
    if seed is None:
        seed = random.randint(0, 2**32 - 1)

    logger.info(f"[{job_id}] starting image generation workflow")

    if await _image_lease_is_lost(lease_lost_event):
        return {"error": "GPU lease was lost"}

    # Load and substitute the workflow.
    try:
        workflow_path = WORKFLOWS_DIR / workflow_name
        if not workflow_path.exists():
            return {"error": "image workflow was not found"}

        with workflow_path.open("r") as f:
            graph = json.load(f)

        spec = WORKFLOW_NODE_MAP.get(workflow_name)
        if not spec:
            return {"error": "image workflow shape is unsupported"}

        pos_id = spec["positive_node"]
        if pos_id not in graph:
            return {"error": "image workflow is missing its prompt node"}
        graph[pos_id]["inputs"]["text"] = prompt

        seed_id = spec["seed_node"]
        if seed_id not in graph:
            return {"error": "image workflow is missing its seed node"}
        graph[seed_id]["inputs"][spec["seed_field"]] = seed

    except Exception:
        return {"error": "workflow load/substitute failed"}

    # Submit to ComfyUI.
    client_id = str(uuid.uuid4())
    try:
        resp = await _http_request(
            "post",
            f"{COMFY_URL}/prompt",
            json={"prompt": graph, "client_id": client_id},
            timeout=30,
        )
        resp.raise_for_status()
        data = resp.json()
        if data.get("node_errors"):
            return {"error": f"ComfyUI rejected the image workflow: {data['node_errors']}"[:500]}
        prompt_id = data["prompt_id"]
    except requests.HTTPError as e:
        # ComfyUI's prompt-validation failures (e.g. a workflow referencing
        # a checkpoint/model that isn't actually provisioned) land here as
        # a non-2xx response with the real reason in the body -- surface it
        # instead of a generic message, so a misconfigured workflow doesn't
        # require a container-log dive to diagnose.
        detail = ""
        try:
            detail = e.response.text[:500]
        except Exception:
            pass
        return {"error": f"ComfyUI image prompt submission failed: {detail or e}"[:600]}
    except Exception as e:
        return {"error": f"ComfyUI image prompt submission failed: {e}"[:600]}

    logger.info(f"[{job_id}] submitted image workflow to ComfyUI")

    # Poll for completion.
    deadline = time.time() + 300  # 5 min timeout
    poll_interval = 1.0
    while time.time() < deadline:
        if await _image_lease_is_lost(lease_lost_event, prompt_id):
            return {"error": "GPU lease was lost"}
        try:
            resp = await _http_request(
                "get", f"{COMFY_URL}/history/{prompt_id}", timeout=10
            )
            resp.raise_for_status()
            history = resp.json()
            if prompt_id in history:
                # Success — extract outputs.
                record = history[prompt_id]
                images = []
                for node_output in record.get("outputs", {}).values():
                    for img in node_output.get("images", []):
                        images.append(img)

                if not images:
                    return {"error": "ComfyUI returned no images"}

                if await _image_lease_is_lost(lease_lost_event, prompt_id):
                    return {"error": "GPU lease was lost"}

                view_urls = [
                    f"{COMFY_PUBLIC_URL}/view?"
                    + "&".join(
                        f"{k}={v}"
                        for k, v in [
                            ("filename", img.get("filename", "")),
                            ("subfolder", img.get("subfolder", "")),
                            ("type", img.get("type", "output")),
                        ]
                    )
                    for img in images
                ]
                # Mirrors orchestrator/tools/imagegen.py's _host_path(): the
                # video job path (video.py) already includes host_paths in
                # its result, but this image path previously didn't, which
                # left callers needing a host-filesystem path (e.g. the
                # content pipeline's ffmpeg assembly stage) with no way to
                # locate the file ComfyUI actually wrote.
                host_paths = [
                    "/".join(
                        [COMFY_OUTPUT_HOST_DIR.rstrip("/")]
                        + ([img["subfolder"]] if img.get("subfolder") else [])
                        + [img.get("filename", "")]
                    )
                    for img in images
                ]

                logger.info(f"[{job_id}] image gen complete: {len(images)} images")
                return {
                    "prompt_id": prompt_id,
                    "workflow": workflow_name,
                    "seed": seed,
                    "files": [img.get("filename", "") for img in images],
                    "host_paths": host_paths,
                    "view_urls": view_urls,
                }
        except Exception:
            logger.error(f"[{job_id}] image history poll failed")

        await asyncio.sleep(poll_interval)

    return {"error": "image generation timed out after 300s"}


async def post_memory_writeback(
    job_id: str, job_type: str, params: dict, status: str, result: dict | None, error: str | None
) -> None:
    """Fire-and-forget memory writeback to the orchestrator (Phase 7).

    Gated by params.memory_write (default True) so a caller can opt out per
    job. Best-effort: any failure is logged and swallowed — memory is an
    enhancement, never a reason to fail a job that already completed.
    """
    if not params.get("memory_write", True):
        return

    prompt = params.get("prompt", "")
    if status == "done" and result:
        files = result.get("files", [])
        summary = (
            f"generated {len(files)} file(s) via {result.get('workflow', job_type)}"
            f" (seed={result.get('seed')})"
        )
    else:
        summary = f"failed: {error}" if error else status

    try:
        await _http_request(
            "post",
            f"{ORCH_INTERNAL_URL}/internal/memory/job",
            json={
                "job_id": job_id,
                "type": job_type,
                "status": status,
                "prompt": prompt,
                "summary": summary,
                "meta": {"workflow": params.get("workflow")},
            },
            timeout=15,
        )
    except Exception:
        logger.warning(f"[{job_id}] memory writeback failed")


TERMINAL_STATUSES = {"cancelled", "done", "error"}
CANCEL_STATUSES = {"cancel_requested", "cancelled"}


async def _revision_update(state, job_id, update, retries=5):
    """Apply a KV update against the latest revision, retrying races safely."""
    for attempt in range(retries):
        entry = await state.kv.get(job_id)
        current = json.loads(entry.value.decode())
        candidate = update(current.copy())
        if candidate is None:
            return current
        candidate["updated_at"] = datetime.utcnow().isoformat()
        try:
            await state.kv.update(
                job_id,
                json.dumps(candidate).encode(),
                last=entry.revision,
            )
            return candidate
        except KeyWrongLastSequenceError:
            if attempt == retries - 1:
                raise
    raise RuntimeError("unreachable KV revision retry state")


async def _claim_running(state, job_id):
    attempt_id = str(uuid.uuid4())

    def transition(job):
        status = job.get("status")
        if status in TERMINAL_STATUSES or status == "running":
            return None
        if status == "cancel_requested":
            job["status"] = "cancelled"
            job["result"] = None
            job["error"] = None
            return job
        if status != "queued":
            raise RuntimeError("unsupported job status")
        job["status"] = "running"
        job["attempt_id"] = attempt_id
        return job

    job = await _revision_update(state, job_id, transition)
    return job, job.get("attempt_id") == attempt_id


async def _record_lease(state, job_id, lease_id, fencing_token):
    def transition(job):
        if job.get("status") in TERMINAL_STATUSES:
            return None
        if job.get("status") == "cancel_requested":
            job["status"] = "cancelled"
            job["result"] = None
            job["error"] = None
            return job
        job["lease_id"] = lease_id
        job["fencing_token"] = fencing_token
        return job

    return await _revision_update(state, job_id, transition)


async def _write_terminal(state, job_id, status, result=None, error=None):
    def transition(job):
        current = job.get("status")
        if current in TERMINAL_STATUSES:
            return None
        job["lease_id"] = None
        job["fencing_token"] = None
        if current in CANCEL_STATUSES or status == "cancelled":
            job["status"] = "cancelled"
            job["result"] = None
            job["error"] = None
        elif status == "done":
            job["status"] = "done"
            job["result"] = result
            job["error"] = None
        else:
            job["status"] = "error"
            job["result"] = None
            job["error"] = error
        return job

    return await _revision_update(state, job_id, transition)


async def _release_gpu_lease(job_id: str, lease_id: str, fencing_token: int) -> None:
    try:
        release = await _http_request(
            "post",
            f"{ORCH_INTERNAL_URL}/internal/gpu/release",
            json={"lease_id": lease_id, "fencing_token": fencing_token},
            timeout=10,
        )
        if release.status_code != 200:
            logger.error(f"[{job_id}] GPU release failed: rejected response")
            return
        try:
            release_body = release.json()
        except Exception:
            logger.error(f"[{job_id}] GPU release failed: malformed response")
            return
        if isinstance(release_body, dict) and release_body.get("released") is True:
            logger.info(f"[{job_id}] GPU lease released")
        else:
            logger.error(f"[{job_id}] GPU release failed: release not confirmed")
    except Exception:
        logger.error(f"[{job_id}] GPU release request failed")


async def _recover_redelivered_running_job(state, job_id, job_data) -> bool:
    """Recover only when the recorded lease is exactly proven invalid."""
    lease_id = job_data.get("lease_id")
    fencing_token = job_data.get("fencing_token")
    if (
        not isinstance(lease_id, str)
        or not lease_id
        or type(fencing_token) is not int
    ):
        return False
    try:
        response = await _http_request(
            "post",
            f"{ORCH_INTERNAL_URL}/internal/gpu/lease-status",
            json={"lease_id": lease_id},
            timeout=10,
        )
        if response.status_code != 200:
            return False
        heartbeat = response.json()
    except Exception:
        logger.error(f"[{job_id}] stale execution lease check failed")
        return False
    if heartbeat == {"valid": True}:
        return False
    if heartbeat != {"valid": False}:
        return False

    def transition(current):
        status = current.get("status")
        if status in TERMINAL_STATUSES:
            return None
        if status == "cancel_requested":
            current["status"] = "cancelled"
            current["result"] = None
            current["error"] = None
            current["lease_id"] = None
            current["fencing_token"] = None
            return current
        if (
            status != "running"
            or current.get("lease_id") != lease_id
            or current.get("fencing_token") != fencing_token
        ):
            return None
        current["status"] = "error"
        current["result"] = None
        current["error"] = "worker execution interrupted"
        current["lease_id"] = None
        current["fencing_token"] = None
        return current

    try:
        recovered = await _revision_update(state, job_id, transition)
    except Exception:
        logger.error(f"[{job_id}] stale execution recovery write failed")
        return False
    return recovered.get("status") in TERMINAL_STATUSES


def _parse_gpu_grant(response):
    if response is None or response.status_code != 200:
        return None
    try:
        grant = response.json()
    except Exception:
        return None
    if not isinstance(grant, dict):
        return None
    lease_id = grant.get("lease_id")
    fencing_token = grant.get("fencing_token")
    if not isinstance(lease_id, str) or not lease_id or type(fencing_token) is not int:
        return None
    return lease_id, fencing_token


async def _terminalize_interrupted(state, job_id):
    terminal_task = asyncio.create_task(
        _write_terminal(
            state,
            job_id,
            "error",
            result=None,
            error="worker execution interrupted",
        )
    )
    try:
        return await asyncio.shield(terminal_task)
    except asyncio.CancelledError:
        return await terminal_task


async def process_job(state: WorkerState, job_id: str) -> bool:
    """Execute one claimed job and report whether its terminal state is durable."""
    try:
        job_data, claimed = await _claim_running(state, job_id)
    except Exception:
        logger.error(f"[{job_id}] job execution claim failed")
        return False

    if job_data.get("status") in TERMINAL_STATUSES:
        logger.info(f"[{job_id}] skipping terminal job: {job_data['status']}")
        return True
    if not claimed:
        logger.warning(
            f"[{job_id}] job is already running; leaving message unacknowledged"
        )
        return await _recover_redelivered_running_job(state, job_id, job_data)

    job_type = job_data.get("type", "image")
    params = job_data.get("params", {})
    logger.info(f"[{job_id}] processing: type={job_type}")

    acquire_task = asyncio.create_task(
        _http_request(
            "post",
            f"{ORCH_INTERNAL_URL}/internal/gpu/acquire",
            json={"lane": "IMAGEGEN", "holder": job_id, "ttl": 900},
            timeout=180,
        )
    )
    try:
        response = await asyncio.shield(acquire_task)
    except asyncio.CancelledError as cancellation:
        try:
            response = await acquire_task
        except Exception:
            response = None
        grant = _parse_gpu_grant(response)
        if grant is not None:
            lease_id, fencing_token = grant
            release_task = asyncio.create_task(
                _release_gpu_lease(job_id, lease_id, fencing_token)
            )
            try:
                await asyncio.shield(release_task)
            except asyncio.CancelledError:
                await release_task
        try:
            await _terminalize_interrupted(state, job_id)
        except Exception:
            logger.error(f"[{job_id}] interrupted terminal status write failed")
        raise cancellation
    except Exception:
        response = None

    grant = _parse_gpu_grant(response)
    if grant is not None:
        lease_id, fencing_token = grant
        logger.info(f"[{job_id}] GPU lease granted")
    else:
        error_msg = "GPU acquire request failed"
        logger.error(f"[{job_id}] {error_msg}")
        try:
            terminal = await _write_terminal(state, job_id, "error", error=error_msg)
        except Exception:
            logger.error(f"[{job_id}] terminal status write failed")
            return False
        return terminal.get("status") in TERMINAL_STATUSES

    result = None
    error_msg = None
    desired_status = "error"
    stop_heartbeat = asyncio.Event()
    lease_lost = asyncio.Event()
    heartbeat_task = None
    preserved_terminal = None
    cancelled_error = None
    try:
        latest = await _record_lease(state, job_id, lease_id, fencing_token)
        if latest.get("status") in TERMINAL_STATUSES:
            preserved_terminal = latest
        elif latest.get("status") in CANCEL_STATUSES:
            desired_status = "cancelled"
        else:
            heartbeat_task = asyncio.create_task(
                heartbeat_loop(state, lease_id, stop_heartbeat, lease_lost)
            )
            if job_type == "image":
                result = await process_image_job(
                    state,
                    job_id,
                    params,
                    lease_id,
                    lease_lost_event=lease_lost,
                )
                if "error" in result:
                    error_msg = result["error"]
                else:
                    desired_status = "done"
            elif job_type == "video":
                result = await execute_video_job(
                    job_id,
                    params,
                    state.kv,
                    lease_lost_event=lease_lost,
                )
                desired_status = "done"
            else:
                error_msg = "unknown job type"
            if lease_lost.is_set():
                desired_status = "error"
                error_msg = "GPU lease was lost"
                result = None
    except VideoCancelled as exc:
        desired_status = "cancelled"
        result = None
        logger.info(
            f"[{job_id}] video cancelled: prompt_id={exc.prompt_id or 'not-submitted'}"
        )
    except VideoExecutionError:
        error_msg = "video execution failed"
        result = None
        logger.error(f"[{job_id}] video execution failed")
    except asyncio.CancelledError as exc:
        cancelled_error = exc
        result = None
    except Exception:
        error_msg = "execution failed unexpectedly"
        result = None
        logger.error(f"[{job_id}] execution failed unexpectedly")
    finally:
        stop_heartbeat.set()
        if heartbeat_task is not None:
            try:
                await heartbeat_task
            except asyncio.CancelledError as exc:
                if cancelled_error is None:
                    cancelled_error = exc
            except Exception:
                logger.error(f"[{job_id}] heartbeat cleanup failed")

        if lease_lost.is_set() and preserved_terminal is None:
            desired_status = "error"
            error_msg = "GPU lease was lost"
            result = None

        release_task = asyncio.create_task(
            _release_gpu_lease(job_id, lease_id, fencing_token)
        )
        try:
            await asyncio.shield(release_task)
        except asyncio.CancelledError as exc:
            if cancelled_error is None:
                cancelled_error = exc
            await release_task

    if preserved_terminal is not None:
        logger.info(
            f"[{job_id}] preserving concurrent terminal status: "
            f"{preserved_terminal['status']}"
        )
        return True

    if cancelled_error is not None:
        desired_status = "error"
        error_msg = "worker execution interrupted"
        result = None
    elif lease_lost.is_set():
        desired_status = "error"
        error_msg = "GPU lease was lost"
        result = None

    terminal_task = asyncio.create_task(
        _write_terminal(
            state,
            job_id,
            desired_status,
            result=result,
            error=error_msg,
        )
    )
    try:
        terminal = await asyncio.shield(terminal_task)
    except asyncio.CancelledError as exc:
        if cancelled_error is None:
            cancelled_error = exc
        terminal = await terminal_task
    except Exception:
        logger.error(f"[{job_id}] terminal status write failed")
        if cancelled_error is not None:
            raise cancelled_error
        return False

    if cancelled_error is not None:
        raise cancelled_error

    status = terminal.get("status")
    logger.info(f"[{job_id}] job complete: status={status}")
    await post_memory_writeback(
        job_id,
        job_type,
        params,
        status,
        terminal.get("result"),
        terminal.get("error"),
    )
    return status in TERMINAL_STATUSES


async def consume_jobs(state: WorkerState) -> None:
    """Pull consumer — process jobs from the JOBS stream."""
    try:
        # Subscribe as a durable push consumer on the JOBS stream.
        # Durable name ensures messages are persisted and redelivered if we crash.
        subscription = await state.js.subscribe(
            "jobs.submit",
            durable="job-worker",
        )

        logger.info("Worker ready — consuming jobs from NATS JetStream")

        while state.running:
            try:
                # Get next message with timeout.
                message = await subscription.next_msg(timeout=10)
                if not message:
                    continue

                job_id = message.data.decode().strip()
                logger.info(f"Dequeued job: {job_id}")

                # Process the job.
                terminal_is_durable = await process_job(state, job_id)

                # Ack only after the terminal KV record is durable. Otherwise
                # JetStream retains the message for redelivery.
                if terminal_is_durable:
                    await message.ack()

            except nats.errors.TimeoutError:
                # Normal — no messages ready.
                pass
            except Exception:
                logger.error("job consumer iteration failed")
                await asyncio.sleep(1)

    except Exception:
        logger.error("job subscription setup failed")
        state.running = False


async def main():
    """Connect to NATS and start the job consumer."""
    state = WorkerState()

    try:
        state.nc = await nats.connect(NATS_URL)
        state.js = state.nc.jetstream()

        # Ensure JOB_STATUS KV exists.
        try:
            state.kv = await state.js.key_value("JOB_STATUS")
        except nats.js.errors.NotFoundError:
            logger.warning("JOB_STATUS KV bucket not found; orchestrator should create it")
            state.kv = await state.js.create_key_value(bucket="JOB_STATUS")

        logger.info("Connected to NATS")

        # Start consuming jobs.
        await consume_jobs(state)

    except Exception:
        logger.error("worker setup failed")
    finally:
        if state.nc:
            await state.nc.close()


if __name__ == "__main__":
    asyncio.run(main())
