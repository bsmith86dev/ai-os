"""Image generation tool — submits curated workflows to ComfyUI.

Pipeline:
  1. Load an API-format workflow JSON from $WORKFLOWS_DIR.
  2. Substitute the positive prompt + seed into the well-known node IDs
     (documented in comfyui/workflows/README.md and mirrored in
     WORKFLOW_NODE_MAP below).
  3. Acquire the GPU controller's GEN lane — restores ai-comfyui if the
     traffic controller evicted it during an LLM/vision call.
  4. POST /prompt; poll /history/{prompt_id} until the run completes or
     times out.
  5. Record generation provenance (prompt, seed, output hash) to the event log.
  6. Return {prompt_id, workflow, seed, files, host_paths, view_urls}.

Outputs land in data/comfyui/output/ on the host (the same bind ComfyUI
already uses). The orchestrator does not need to mount that directory —
files are reachable via ComfyUI's /view endpoint, which is what the
OpenAI-compat clients expect anyway.
"""
from __future__ import annotations

import json
import os
import random
import time
import uuid
from pathlib import Path
from typing import Any
from urllib.parse import urlencode

import requests

from gpu_controller import GPUTrafficController
from safety.provenance import record_generation

COMFY_URL = os.getenv("COMFY_URL", "http://ai-comfyui:8188")
# What `view_urls` in the response should point at — i.e. the URL a
# client outside the docker network will actually be able to fetch.
# `ai-comfyui` only resolves inside the bridge network.
COMFY_PUBLIC_URL = os.getenv("COMFY_PUBLIC_URL", "http://127.0.0.1:8188")
# Where ComfyUI's output/ ends up on the host filesystem. Depends on
# the user's data/comfyui layout: flat (data/comfyui/output) vs the
# nested install we ship with (data/comfyui/ComfyUI/output).
COMFY_OUTPUT_HOST_DIR = os.getenv("COMFY_OUTPUT_HOST_DIR", "data/comfyui/ComfyUI/output")
WORKFLOWS_DIR = Path(os.getenv("WORKFLOWS_DIR", "/workflows"))
DEFAULT_WORKFLOW = os.getenv("DEFAULT_WORKFLOW", "sd15_txt2img.json")

# Where positive-prompt and seed live in each curated workflow.
# Documented in comfyui/workflows/README.md. Add a row when shipping a
# workflow with a new shape.
WORKFLOW_NODE_MAP: dict[str, dict[str, str]] = {
    "sd15_txt2img.json":     {"positive_node": "2", "seed_node": "5", "seed_field": "seed"},
    "sdxl_txt2img.json":     {"positive_node": "2", "seed_node": "5", "seed_field": "seed"},
    "flux_dev_txt2img.json": {"positive_node": "4", "seed_node": "6", "seed_field": "noise_seed"},
}

gpu = GPUTrafficController()


def list_workflows() -> list[str]:
    """All workflow JSONs known to this tool (filename only)."""
    if not WORKFLOWS_DIR.exists():
        return []
    return sorted(p.name for p in WORKFLOWS_DIR.glob("*.json"))


def _load_workflow(name: str) -> dict[str, Any]:
    path = WORKFLOWS_DIR / name
    if not path.exists():
        raise FileNotFoundError(f"workflow not found: {path}")
    with path.open(encoding="utf-8") as f:
        return json.load(f)


def _substitute(workflow: dict[str, Any], name: str,
                prompt: str, seed: int) -> dict[str, Any]:
    spec = WORKFLOW_NODE_MAP.get(name)
    if not spec:
        raise ValueError(
            f"unknown workflow shape: {name!r}. "
            f"Add it to WORKFLOW_NODE_MAP in tools/imagegen.py."
        )

    pos_id = spec["positive_node"]
    if pos_id not in workflow:
        raise ValueError(f"workflow {name!r} missing expected positive node {pos_id!r}")
    workflow[pos_id]["inputs"]["text"] = prompt

    seed_id = spec["seed_node"]
    if seed_id not in workflow:
        raise ValueError(f"workflow {name!r} missing expected seed node {seed_id!r}")
    workflow[seed_id]["inputs"][spec["seed_field"]] = seed

    return workflow


def _submit(graph: dict[str, Any], client_id: str) -> str:
    r = requests.post(
        f"{COMFY_URL}/prompt",
        json={"prompt": graph, "client_id": client_id},
        timeout=30,
    )
    r.raise_for_status()
    data = r.json()
    if data.get("node_errors"):
        raise RuntimeError(f"ComfyUI rejected workflow: {data['node_errors']}")
    return data["prompt_id"]


def _wait(prompt_id: str, timeout: float, poll_interval: float = 1.0) -> dict[str, Any]:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        r = requests.get(f"{COMFY_URL}/history/{prompt_id}", timeout=10)
        r.raise_for_status()
        history = r.json()
        if prompt_id in history:
            return history[prompt_id]
        time.sleep(poll_interval)
    raise TimeoutError(f"image generation timed out after {timeout}s")


def _extract_outputs(record: dict[str, Any]) -> list[dict[str, str]]:
    """Pull image entries out of a /history record. Each is a dict with
    filename / subfolder / type per ComfyUI's own format."""
    out: list[dict[str, str]] = []
    for node_output in record.get("outputs", {}).values():
        for img in node_output.get("images", []):
            out.append({
                "filename": img.get("filename", ""),
                "subfolder": img.get("subfolder", ""),
                "type": img.get("type", "output"),
            })
    return out


def _view_url(image: dict[str, str], base: str = COMFY_PUBLIC_URL) -> str:
    """ComfyUI's /view URL — what an OpenAI-compat client would expect.

    Uses COMFY_PUBLIC_URL (default http://127.0.0.1:8188) so clients
    outside the docker network can actually fetch the result.
    """
    qs = urlencode({
        "filename": image["filename"],
        "subfolder": image["subfolder"],
        "type": image["type"],
    })
    return f"{base}/view?{qs}"


def _host_path(image: dict[str, str]) -> str:
    """Where the file lives on the host, given COMFY_OUTPUT_HOST_DIR."""
    parts = [COMFY_OUTPUT_HOST_DIR.rstrip("/")]
    if image["subfolder"]:
        parts.append(image["subfolder"])
    parts.append(image["filename"])
    return "/".join(parts)


def generate_image(
    prompt: str,
    *,
    workflow: str | None = None,
    seed: int | None = None,
    timeout: float = 180.0,
    face_consent_token: str | None = None,
) -> dict[str, Any]:
    """Generate one image. Synchronous; blocks until ComfyUI is done.

    Args:
        prompt: Text prompt for image generation.
        workflow: Workflow name (e.g., "sd15_txt2img.json").
        seed: Random seed for reproducibility.
        timeout: Max seconds to wait for generation.
        face_consent_token: Consent token if face manipulation is requested
          (reserved for future face-swap workflows).

    Returns:
      {
        "prompt_id": <comfyui id>,
        "workflow":  <filename used>,
        "seed":      <int actually used>,
        "files":     [<filenames>],
        "host_paths":[<paths under data/comfyui/output/>],
        "view_urls": [<COMFY_URL/view?...>],
      }
    """
    if face_consent_token and not os.getenv("CONSENT_FACE_CLONE"):
        raise PermissionError(
            "CONSENT_FACE_CLONE is not enabled. "
            "Set CONSENT_FACE_CLONE=1 in .env to use face operations."
        )

    workflow_name = workflow or DEFAULT_WORKFLOW
    graph = _load_workflow(workflow_name)

    used_seed = seed if seed is not None else random.randint(0, 2**32 - 1)
    graph = _substitute(graph, workflow_name, prompt, used_seed)

    client_id = str(uuid.uuid4())

    with gpu.acquire("GEN"):
        prompt_id = _submit(graph, client_id)
        record = _wait(prompt_id, timeout=timeout)

    images = _extract_outputs(record)
    if not images:
        raise RuntimeError("ComfyUI returned no images")

    host_paths = [_host_path(i) for i in images]
    consent_tokens = {}
    if face_consent_token:
        consent_tokens["face_clone"] = face_consent_token

    for host_path in host_paths:
        try:
            record_generation(
                kind="image",
                model=workflow_name,
                input_prompt=prompt,
                output_file=host_path,
                seed=used_seed,
                workflow=workflow_name,
                consent_tokens=consent_tokens if consent_tokens else None,
            )
        except Exception:
            pass

    return {
        "prompt_id": prompt_id,
        "workflow": workflow_name,
        "seed": used_seed,
        "files": [i["filename"] for i in images],
        "host_paths": host_paths,
        "view_urls": [_view_url(i) for i in images],
    }
