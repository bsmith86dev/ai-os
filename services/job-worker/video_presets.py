"""Immutable registry and workflow builder for local Wan video presets."""

from __future__ import annotations

import copy
import json
import os
import uuid
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Mapping


def _default_workflows_dir() -> Path:
    # Only valid for the repo's own dev-time layout
    # (services/job-worker/video_presets.py, 2 levels under the repo
    # root). The container copies this file flat into /app, where this
    # would raise — WORKFLOWS_DIR is always set there, so this default
    # must stay lazy and only run when the env var is actually absent.
    return Path(__file__).resolve().parents[2] / "comfyui" / "workflows"


_env_workflows_dir = os.getenv("WORKFLOWS_DIR")
WORKFLOWS_DIR = Path(_env_workflows_dir) if _env_workflows_dir else _default_workflows_dir()
_DEFAULT_PROMPT = "A cinematic landscape"
_NEGATIVE_PROMPT = (
    "oversaturated, overexposed, static, blurry details, subtitles, low quality, "
    "jpeg artifacts, deformed, disfigured, malformed limbs, fused fingers, "
    "cluttered background"
)


@dataclass(frozen=True)
class VideoPreset:
    """A fixed video execution contract backed by a curated workflow."""

    workflow: str
    model: str
    encoder: str
    vae: str
    width: int
    height: int
    frames: int
    fps: int
    steps: int
    cfg: int
    positive_node: str
    seed_node: str
    latent_node: str
    create_video_node: str
    output_node: str
    timeout_seconds: int
    latent_class: str


PRESETS: Mapping[str, VideoPreset] = MappingProxyType(
    {
        "fast": VideoPreset(
            workflow="wan21_t2v_fast_api.json",
            model="wan2.1_t2v_1.3B_fp16.safetensors",
            encoder="umt5_xxl_fp8_e4m3fn_scaled.safetensors",
            vae="wan_2.1_vae.safetensors",
            width=832,
            height=480,
            frames=81,
            fps=16,
            steps=30,
            cfg=6,
            positive_node="6",
            seed_node="3",
            latent_node="40",
            create_video_node="49",
            output_node="50",
            timeout_seconds=1800,
            latent_class="EmptyHunyuanLatentVideo",
        ),
        "quality": VideoPreset(
            workflow="wan22_t2v_quality_api.json",
            model="wan2.2_ti2v_5B_fp16.safetensors",
            encoder="umt5_xxl_fp8_e4m3fn_scaled.safetensors",
            vae="wan2.2_vae.safetensors",
            width=1280,
            height=704,
            frames=81,
            fps=24,
            steps=20,
            cfg=5,
            positive_node="6",
            seed_node="3",
            latent_node="55",
            create_video_node="57",
            output_node="58",
            timeout_seconds=3600,
            latent_class="Wan22ImageToVideoLatent",
        ),
    }
)


def get_preset(name: str) -> VideoPreset:
    """Return a registry-owned preset, rejecting arbitrary workflow names."""

    try:
        return PRESETS[name]
    except (KeyError, TypeError) as exc:
        raise ValueError(f"unknown video preset: {name}") from exc


def _workflow_path(preset: VideoPreset) -> Path:
    root = WORKFLOWS_DIR.resolve()
    path = (root / preset.workflow).resolve()
    if Path(preset.workflow).name != preset.workflow or path.parent != root:
        raise ValueError("invalid registry workflow path")
    return path


def _expected_workflow(preset: VideoPreset) -> dict:
    graph = {
        "3": {
            "class_type": "KSampler",
            "inputs": {
                "seed": 0,
                "steps": preset.steps,
                "cfg": preset.cfg,
                "sampler_name": "uni_pc",
                "scheduler": "simple",
                "denoise": 1,
                "model": ["48", 0],
                "positive": ["6", 0],
                "negative": ["7", 0],
                "latent_image": [preset.latent_node, 0],
            },
        },
        "6": {
            "class_type": "CLIPTextEncode",
            "inputs": {"text": _DEFAULT_PROMPT, "clip": ["38", 0]},
        },
        "7": {
            "class_type": "CLIPTextEncode",
            "inputs": {"text": _NEGATIVE_PROMPT, "clip": ["38", 0]},
        },
        "8": {
            "class_type": "VAEDecode",
            "inputs": {"samples": ["3", 0], "vae": ["39", 0]},
        },
        "37": {
            "class_type": "UNETLoader",
            "inputs": {
                "unet_name": preset.model,
                "weight_dtype": "default",
            },
        },
        "38": {
            "class_type": "CLIPLoader",
            "inputs": {
                "clip_name": preset.encoder,
                "type": "wan",
                "device": "default",
            },
        },
        "39": {
            "class_type": "VAELoader",
            "inputs": {"vae_name": preset.vae},
        },
        "48": {
            "class_type": "ModelSamplingSD3",
            "inputs": {"shift": 8, "model": ["37", 0]},
        },
        preset.create_video_node: {
            "class_type": "CreateVideo",
            "inputs": {"images": ["8", 0], "fps": preset.fps},
        },
        preset.output_node: {
            "class_type": "SaveVideo",
            "inputs": {
                "video": [preset.create_video_node, 0],
                "filename_prefix": "video/aios_video",
                "format": "auto",
                "codec": "auto",
            },
        },
    }
    latent_inputs = {
        "width": preset.width,
        "height": preset.height,
        "length": preset.frames,
        "batch_size": 1,
    }
    if preset.latent_class == "Wan22ImageToVideoLatent":
        latent_inputs = {"vae": ["39", 0], **latent_inputs}
    graph[preset.latent_node] = {
        "class_type": preset.latent_class,
        "inputs": latent_inputs,
    }
    return graph


def _strictly_equal(actual: object, expected: object) -> bool:
    if type(actual) is not type(expected):
        return False
    if isinstance(expected, dict):
        return actual.keys() == expected.keys() and all(
            _strictly_equal(actual[key], value) for key, value in expected.items()
        )
    if isinstance(expected, list):
        return len(actual) == len(expected) and all(
            _strictly_equal(actual_value, expected_value)
            for actual_value, expected_value in zip(actual, expected)
        )
    return actual == expected


def _validate_workflow(graph: object, preset: VideoPreset) -> None:
    expected = _expected_workflow(preset)
    if not isinstance(graph, dict):
        raise ValueError("workflow root must be an object")
    if graph.keys() != expected.keys():
        raise ValueError("workflow node set does not match the preset")
    for node_id, expected_node in expected.items():
        node = graph[node_id]
        if not isinstance(node, dict) or node.keys() != expected_node.keys():
            raise ValueError(f"node {node_id} has an invalid shape")
        if node["class_type"] != expected_node["class_type"]:
            raise ValueError(
                f"node {node_id} must be {expected_node['class_type']}"
            )
        if not _strictly_equal(node["inputs"], expected_node["inputs"]):
            raise ValueError(f"node {node_id} inputs do not match the preset")


def _validate_job_id(job_id: str) -> str:
    try:
        parsed = uuid.UUID(job_id)
    except (AttributeError, TypeError, ValueError) as exc:
        raise ValueError("invalid video job id") from exc
    if parsed.version != 4 or str(parsed) != job_id.lower():
        raise ValueError("invalid video job id")
    return str(parsed)


def build_workflow(name: str, prompt: str, seed: int, job_id: str) -> dict:
    """Build a private API graph with only job-scoped inputs substituted."""

    preset = get_preset(name)
    canonical_job_id = _validate_job_id(job_id)
    try:
        with _workflow_path(preset).open(encoding="utf-8") as handle:
            source = json.load(handle)
        _validate_workflow(source, preset)
    except (OSError, json.JSONDecodeError, ValueError) as exc:
        raise ValueError(f"invalid {name} workflow: {exc}") from exc

    graph = copy.deepcopy(source)
    graph[preset.positive_node]["inputs"]["text"] = prompt
    graph[preset.seed_node]["inputs"]["seed"] = seed
    graph[preset.output_node]["inputs"]["filename_prefix"] = (
        f"video/aios_video_{canonical_job_id}"
    )
    return graph
