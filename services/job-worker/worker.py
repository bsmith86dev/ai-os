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

# Set up logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger(__name__)

NATS_URL = os.getenv("NATS_URL", "nats://localhost:4222")
ORCH_INTERNAL_URL = os.getenv("ORCH_INTERNAL_URL", "http://localhost:8000")
COMFY_URL = os.getenv("COMFY_URL", "http://localhost:8188")
COMFY_PUBLIC_URL = os.getenv("COMFY_PUBLIC_URL", "http://127.0.0.1:8188")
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


async def heartbeat_loop(state: WorkerState, lease_id: str, duration: float):
    """Send periodic heartbeats to keep the GPU lease alive. Runs for ~duration seconds."""
    deadline = time.time() + duration
    while time.time() < deadline and state.running:
        await asyncio.sleep(min(5, duration / 4))  # Heartbeat every 5s or 1/4 duration
        try:
            resp = requests.post(
                f"{ORCH_INTERNAL_URL}/internal/gpu/heartbeat",
                json={"lease_id": lease_id},
                timeout=10,
            )
            if resp.status_code != 200:
                logger.warning(
                    f"heartbeat failed: {resp.status_code} {resp.text[:100]}"
                )
        except Exception as e:
            logger.error(f"heartbeat error: {e}")


async def process_image_job(
    state: WorkerState, job_id: str, params: dict, lease_id: str
) -> dict:
    """Execute an image generation job via ComfyUI. Returns result dict."""
    prompt = params.get("prompt", "")
    workflow_name = params.get("workflow", "sd15_txt2img.json")
    seed = params.get("seed")
    if seed is None:
        seed = random.randint(0, 2**32 - 1)

    logger.info(f"[{job_id}] image gen: prompt={prompt[:50]} workflow={workflow_name}")

    # Load and substitute the workflow.
    try:
        workflow_path = WORKFLOWS_DIR / workflow_name
        if not workflow_path.exists():
            return {"error": f"workflow not found: {workflow_name}"}

        with workflow_path.open("r") as f:
            graph = json.load(f)

        spec = WORKFLOW_NODE_MAP.get(workflow_name)
        if not spec:
            return {
                "error": f"unknown workflow shape: {workflow_name}. Add to WORKFLOW_NODE_MAP."
            }

        pos_id = spec["positive_node"]
        if pos_id not in graph:
            return {"error": f"workflow missing positive node {pos_id}"}
        graph[pos_id]["inputs"]["text"] = prompt

        seed_id = spec["seed_node"]
        if seed_id not in graph:
            return {"error": f"workflow missing seed node {seed_id}"}
        graph[seed_id]["inputs"][spec["seed_field"]] = seed

    except Exception as e:
        return {"error": f"workflow load/substitute failed: {e}"}

    # Submit to ComfyUI.
    client_id = str(uuid.uuid4())
    try:
        resp = requests.post(
            f"{COMFY_URL}/prompt",
            json={"prompt": graph, "client_id": client_id},
            timeout=30,
        )
        resp.raise_for_status()
        data = resp.json()
        if data.get("node_errors"):
            return {"error": f"ComfyUI rejected workflow: {data['node_errors']}"}
        prompt_id = data["prompt_id"]
    except Exception as e:
        return {"error": f"ComfyUI /prompt failed: {e}"}

    logger.info(f"[{job_id}] submitted to ComfyUI: prompt_id={prompt_id}")

    # Start heartbeating while polling (keep GPU lease alive for ~5 min polling).
    hb_task = asyncio.create_task(heartbeat_loop(state, lease_id, 300))

    # Poll for completion.
    deadline = time.time() + 300  # 5 min timeout
    poll_interval = 1.0
    while time.time() < deadline:
        try:
            resp = requests.get(f"{COMFY_URL}/history/{prompt_id}", timeout=10)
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

                await hb_task
                logger.info(f"[{job_id}] image gen complete: {len(images)} images")
                return {
                    "prompt_id": prompt_id,
                    "workflow": workflow_name,
                    "seed": seed,
                    "files": [img.get("filename", "") for img in images],
                    "view_urls": view_urls,
                }
        except Exception as e:
            logger.error(f"[{job_id}] poll error: {e}")

        await asyncio.sleep(poll_interval)

    await hb_task
    return {"error": "image generation timed out after 300s"}


def post_memory_writeback(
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
        requests.post(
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
    except Exception as e:
        logger.warning(f"[{job_id}] memory writeback failed: {e}")


async def process_job(state: WorkerState, job_id: str) -> None:
    """Load a job from KV, acquire GPU lease, execute, write result, release lease."""
    try:
        # Load job from KV.
        entry = await state.kv.get(job_id)
        job_data = json.loads(entry.value.decode())

        job_type = job_data.get("type", "image")
        params = job_data.get("params", {})

        logger.info(f"[{job_id}] processing: type={job_type}")

        # Update job to RUNNING.
        job_data["status"] = "running"
        job_data["updated_at"] = datetime.utcnow().isoformat()
        await state.kv.put(job_id, json.dumps(job_data).encode())

        # Acquire GPU lease (lane = IMAGEGEN for all job types for now).
        # GPU lane switching can take 30-120 seconds, so use a generous timeout.
        try:
            resp = requests.post(
                f"{ORCH_INTERNAL_URL}/internal/gpu/acquire",
                json={"lane": "IMAGEGEN", "holder": job_id, "ttl": 900},
                timeout=180,
            )
            if resp.status_code != 200:
                logger.error(f"[{job_id}] GPU acquire failed: {resp.status_code} {resp.text}")
                job_data["status"] = "error"
                job_data["error"] = f"Failed to acquire GPU lane: {resp.status_code}"
                await state.kv.put(job_id, json.dumps(job_data).encode())
                return

            grant = resp.json()
            lease_id = grant.get("lease_id")
            fencing_token = grant.get("fencing_token")
            logger.info(f"[{job_id}] GPU lease granted: lease_id={lease_id}")
        except Exception as e:
            logger.error(f"[{job_id}] GPU acquire error: {e}")
            job_data["status"] = "error"
            job_data["error"] = f"GPU acquire error: {e}"
            await state.kv.put(job_id, json.dumps(job_data).encode())
            return

        # Execute job.
        result = None
        error_msg = None
        try:
            if job_type == "image":
                result = await process_image_job(state, job_id, params, lease_id)
                if "error" in result:
                    error_msg = result["error"]
            elif job_type == "video":
                # Stub: video generation not implemented yet.
                error_msg = "video generation not implemented: no media node deployed"
            else:
                error_msg = f"unknown job type: {job_type}"
        except Exception as e:
            logger.error(f"[{job_id}] execution error: {e}")
            error_msg = f"execution error: {e}"

        # Release GPU lease.
        try:
            requests.post(
                f"{ORCH_INTERNAL_URL}/internal/gpu/release",
                json={"lease_id": lease_id, "fencing_token": fencing_token},
                timeout=10,
            )
            logger.info(f"[{job_id}] GPU lease released")
        except Exception as e:
            logger.error(f"[{job_id}] GPU release error: {e}")

        # Write final status to KV.
        job_data["updated_at"] = datetime.utcnow().isoformat()
        if error_msg:
            job_data["status"] = "error"
            job_data["error"] = error_msg
        else:
            job_data["status"] = "done"
            job_data["result"] = result

        await state.kv.put(job_id, json.dumps(job_data).encode())
        logger.info(f"[{job_id}] job complete: status={job_data['status']}")

        # Memory writeback (Phase 7) — record this job in fusion memory.
        post_memory_writeback(
            job_id, job_type, params, job_data["status"], result, error_msg
        )

    except Exception as e:
        logger.error(f"[{job_id}] job processing failed: {e}")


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
                await process_job(state, job_id)

                # Ack the message (auto-ack doesn't work with manual processing).
                await message.ack()

            except nats.errors.TimeoutError:
                # Normal — no messages ready.
                pass
            except Exception as e:
                logger.error(f"consume loop error: {e}")
                await asyncio.sleep(1)

    except Exception as e:
        logger.error(f"subscription setup failed: {e}")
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

        logger.info(f"Connected to NATS: {NATS_URL}")

        # Start consuming jobs.
        await consume_jobs(state)

    except Exception as e:
        logger.error(f"worker setup failed: {e}")
    finally:
        if state.nc:
            await state.nc.close()


if __name__ == "__main__":
    asyncio.run(main())
