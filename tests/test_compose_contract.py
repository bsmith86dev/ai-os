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


def _mount(service: dict, target: str) -> dict:
    matches = [
        volume for volume in service.get("volumes", []) if volume.get("target") == target
    ]
    assert len(matches) == 1, f"expected exactly one mount for {target}"
    return matches[0]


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


def test_video_worker_has_narrow_mounts_and_no_host_or_model_control(
    compose_config: dict,
) -> None:
    worker = compose_config["services"]["ai-job-worker"]

    assert worker.get("ports", []) == []
    assert worker["build"] == {
        "context": "/home/workbench/ai-os",
        "dockerfile": "services/job-worker/Dockerfile",
    }
    assert _mount(worker, "/workflows")["read_only"] is True
    raw = _mount(worker, "/raw-video")
    assert raw["type"] == "volume"
    assert raw["source"] == "video_raw_staging"
    assert raw["read_only"] is True
    verified = _mount(worker, "/verified-video")
    assert verified["type"] == "bind"
    assert verified["source"] == (
        "/home/workbench/ai-os/data/video/verified"
    )
    assert verified.get("read_only", False) is False
    assert _mount(worker, "/memory").get("read_only", False) is False
    for target in (
        "/run/secrets/c2pa/private-key.pem",
        "/run/secrets/c2pa/certificate.pem",
        "/run/secrets/c2pa/root-certificate.pem",
    ):
        secret = _mount(worker, target)
        assert secret["read_only"] is True
        assert secret["type"] == "bind"
        assert secret["bind"]["create_host_path"] is False
    assert worker["cap_drop"] == ["ALL"]
    assert "no-new-privileges:true" in worker["security_opt"]
    assert worker["read_only"] is True
    assert any(value.startswith("/tmp:") for value in worker["tmpfs"])

    forbidden_targets = {
        "/var/run/docker.sock",
        "/comfyui",
        "/models",
        "/hf-cache",
        "/host",
    }
    assert not forbidden_targets.intersection(
        volume["target"] for volume in worker.get("volumes", [])
    )


def test_raw_staging_is_not_served_and_verified_finals_are_read_only_to_api(
    compose_config: dict,
) -> None:
    services = compose_config["services"]
    comfy = services["comfyui"]
    orchestrator = services["ai-orchestrator"]

    assert comfy.get("ports", []) == []
    assert set(comfy["networks"]) == {"generation-network"}
    raw = _mount(comfy, "/comfyui/ComfyUI/output/video")
    assert raw["type"] == "volume"
    assert raw["source"] == "video_raw_staging"
    assert raw.get("read_only", False) is False

    assert "/raw-video" not in {
        volume["target"] for volume in orchestrator.get("volumes", [])
    }
    verified = _mount(orchestrator, "/verified-video")
    assert verified["type"] == "bind"
    assert verified["read_only"] is True
    assert verified["source"] == "/home/workbench/ai-os/data/video/verified"
    assert "/verified-video" not in {
        volume["target"] for volume in comfy.get("volumes", [])
    }
    assert _mount(orchestrator, "/comfy-images")["read_only"] is True
    assert set(orchestrator["networks"]) == {"ai-network", "generation-network"}


def test_generation_network_is_internal_without_worker_or_nats_host_egress(
    compose_config: dict,
) -> None:
    assert compose_config["networks"]["generation-network"]["internal"] is True
    services = compose_config["services"]
    assert set(services["ai-job-worker"]["networks"]) == {"generation-network"}
    assert set(services["ai-nats"]["networks"]) == {"generation-network"}
    assert services["ai-nats"].get("ports", []) == []
    assert set(services["ai-orchestrator"]["networks"]) == {
        "ai-network", "generation-network"
    }


def test_comfyui_local_access_is_cpu_only_profile_gated_and_loopback_only(
    compose_config: dict,
) -> None:
    proxy = compose_config["services"]["comfyui-local-access"]

    assert proxy["profiles"] == ["comfy-access"]
    assert "gpus" not in proxy
    assert set(proxy["networks"]) == {"generation-network"}
    assert proxy["ports"] == [
        {
            "mode": "ingress",
            "target": 8188,
            "published": "8188",
            "protocol": "tcp",
            "host_ip": "127.0.0.1",
        }
    ]
