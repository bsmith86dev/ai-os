"""Asset generation stage: submits a scene to the existing /v1/generate
job queue and polls /v1/jobs/{id} to a terminal state. No new GPU-facing
code — pure reuse of the image/video job system."""
from __future__ import annotations

import time

import requests

_SUBMIT_TIMEOUT = 10
_POLL_TIMEOUT = 10
_DEFAULT_POLL_INTERVAL = 5.0
_TERMINAL_STATUSES = {"done", "error", "cancelled"}


def submit_job(
    orchestrator_base_url: str,
    media_type: str,
    prompt: str,
    *,
    image_workflow: str | None = None,
    video_preset: str | None = None,
) -> str:
    payload: dict = {"type": media_type, "prompt": prompt}
    if media_type == "image" and image_workflow:
        payload["workflow"] = image_workflow
    if media_type == "video" and video_preset:
        payload["preset"] = video_preset
    response = requests.post(
        f"{orchestrator_base_url}/v1/generate", json=payload, timeout=_SUBMIT_TIMEOUT,
    )
    response.raise_for_status()
    return response.json()["job_id"]


def poll_job(
    orchestrator_base_url: str,
    job_id: str,
    *,
    poll_interval: float = _DEFAULT_POLL_INTERVAL,
    timeout_seconds: float = 3600,
) -> dict:
    deadline = time.monotonic() + timeout_seconds
    while True:
        response = requests.get(
            f"{orchestrator_base_url}/v1/jobs/{job_id}", timeout=_POLL_TIMEOUT,
        )
        response.raise_for_status()
        job = response.json()
        if job["status"] in _TERMINAL_STATUSES:
            return job
        if time.monotonic() >= deadline:
            raise TimeoutError(f"job {job_id} did not finish within {timeout_seconds}s")
        time.sleep(poll_interval)
