import json
import os
import subprocess
from pathlib import Path

import pytest


PROJECT_ROOT = Path("/home/workbench/ai-os")
COMPOSE_FILES = (
    "compose/base.yml",
    "compose/runtime.yml",
    "compose/memory.yml",
    "compose/jobs.yml",
    "compose/voice.yml",
    "compose/gpu.yml",
)


@pytest.fixture(scope="module")
def compose_config() -> dict:
    command = [
        "docker",
        "compose",
        "--project-name",
        "ai-os",
        "--project-directory",
        str(PROJECT_ROOT),
        "--env-file",
        str(PROJECT_ROOT / ".env"),
    ]
    for compose_file in COMPOSE_FILES:
        command.extend(("-f", str(PROJECT_ROOT / compose_file)))
    command.extend(("config", "--no-interpolate", "--format", "json"))

    result = subprocess.run(command, capture_output=True, text=True, check=False)
    assert result.returncode == 0, "canonical Docker Compose config command failed"
    return json.loads(result.stdout)


def _bind_source(service: dict, target: str) -> str:
    matching_sources = [
        volume["source"]
        for volume in service.get("volumes", [])
        if volume.get("type") == "bind" and volume.get("target") == target
    ]
    assert len(matching_sources) == 1, f"expected exactly one bind mount for {target}"
    return matching_sources[0]


def test_bind_mounts_resolve_from_repository_root(compose_config: dict) -> None:
    services = compose_config["services"]
    expected_mounts = (
        ("postgres", "/var/lib/postgresql/data", "/home/workbench/ai-os/data/postgres"),
        ("n8n", "/home/node/.n8n", "/home/workbench/ai-os/data/n8n"),
        ("ai-litellm", "/app/config.yaml", "/home/workbench/ai-os/litellm.config.yaml"),
        ("ai-orchestrator", "/memory", "/home/workbench/ai-os/data/memory"),
        ("ai-orchestrator", "/workflows", "/home/workbench/ai-os/comfyui/workflows"),
        ("comfyui", "/comfyui", "/home/workbench/ai-os/data/comfyui"),
    )

    for service_name, target, expected_source in expected_mounts:
        assert _bind_source(services[service_name], target) == expected_source


def test_n8n_is_published_locally_with_local_public_identity(compose_config: dict) -> None:
    n8n = compose_config["services"]["n8n"]
    assert n8n["ports"] == [
        {
            "mode": "ingress",
            "target": 5678,
            "published": "5678",
            "protocol": "tcp",
            "host_ip": "127.0.0.1",
        }
    ]

    environment = n8n["environment"]
    assert environment["N8N_HOST"] == "${N8N_HOST:-127.0.0.1}"
    assert environment["N8N_PROTOCOL"] == "${N8N_PROTOCOL:-http}"
    assert environment["N8N_EDITOR_BASE_URL"] == (
        "${N8N_EDITOR_BASE_URL:-http://127.0.0.1:5678}"
    )
    assert environment["WEBHOOK_URL"] == (
        "${N8N_WEBHOOK_URL:-http://127.0.0.1:5678/}"
    )


def test_no_profile_contains_multiple_heavy_services(compose_config: dict) -> None:
    heavy_services = {"ai-hermes-vllm", "ai-code-vllm", "ai-vision", "comfyui"}
    profile_to_heavy_services: dict[str, set[str]] = {}

    for service_name in heavy_services:
        for profile in compose_config["services"][service_name].get("profiles", []):
            profile_to_heavy_services.setdefault(profile, set()).add(service_name)

    offending_profiles = {
        profile: sorted(service_names)
        for profile, service_names in sorted(profile_to_heavy_services.items())
        if len(service_names) > 1
    }
    assert not offending_profiles, (
        f"profiles containing multiple heavy services: {offending_profiles}"
    )


@pytest.fixture(scope="module")
def rendered_coder_service() -> dict:
    command = [
        "docker",
        "compose",
        "--project-name",
        "ai-os",
        "--project-directory",
        str(PROJECT_ROOT),
        "--env-file",
        str(PROJECT_ROOT / ".env"),
    ]
    for compose_file in COMPOSE_FILES:
        command.extend(("-f", str(PROJECT_ROOT / compose_file)))
    command.extend(("--profile", "coder-gpu", "config", "--format", "json"))

    environment = os.environ.copy()
    environment["CODER_MAX_MODEL_LEN"] = ""
    result = subprocess.run(
        command,
        capture_output=True,
        text=True,
        check=False,
        env=environment,
    )
    assert result.returncode == 0, "canonical coder Compose config command failed"
    return json.loads(result.stdout)["services"]["ai-code-vllm"]


def test_coder_uses_existing_local_checkpoint_read_only(
    rendered_coder_service: dict,
) -> None:
    model_path = "/models/Qwen2.5-Coder-7B-Instruct"
    assert rendered_coder_service["command"][0] == model_path

    model_mounts = [
        volume
        for volume in rendered_coder_service["volumes"]
        if volume.get("target") == model_path
    ]
    assert len(model_mounts) == 1
    assert model_mounts[0]["type"] == "bind"
    assert model_mounts[0]["source"] == (
        "/home/workbench/ai-os/models/Qwen2.5-Coder-7B-Instruct"
    )
    assert model_mounts[0]["read_only"] is True


def test_coder_defaults_to_practical_eight_k_context(
    rendered_coder_service: dict,
) -> None:
    coder_command = rendered_coder_service["command"]
    max_model_len_flag = coder_command.index("--max-model-len")
    assert coder_command[max_model_len_flag + 1] == "8192"
