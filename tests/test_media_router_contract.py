import json
import subprocess

from test_compose_contract import PROJECT_ROOT, compose_config


EXPECTED_LOOPBACK_PORT = [
    {
        "mode": "ingress",
        "target": 8080,
        "published": "8080",
        "protocol": "tcp",
        "host_ip": "127.0.0.1",
    }
]


def _assert_health_router_has_no_host_or_gpu_privileges(service: dict) -> None:
    assert service.get("volumes", []) == []
    assert not service.get("privileged", False)
    assert not service.get("gpus")
    assert not service.get("devices")
    assert not (
        service.get("deploy", {})
        .get("resources", {})
        .get("reservations", {})
        .get("devices")
    )
    assert not service.get("cap_add")
    assert not service.get("security_opt")
    assert not any(
        volume.get("source") == "/var/run/docker.sock"
        or volume.get("target") == "/var/run/docker.sock"
        or "/data" in str(volume.get("source", ""))
        or "/data" in str(volume.get("target", ""))
        for volume in service.get("volumes", [])
    )


def test_media_router_is_packaged_profiled_and_loopback_only(
    compose_config: dict,
) -> None:
    media_router = compose_config["services"]["media-router"]

    assert media_router["build"]["context"] == (
        "/home/workbench/ai-os/ai-media-stack/media-router"
    )
    assert media_router["profiles"] == ["media"]
    _assert_health_router_has_no_host_or_gpu_privileges(media_router)
    assert media_router["ports"] == EXPECTED_LOOPBACK_PORT
    assert set(media_router["networks"]) == {"ai-network", "ai-media-net"}
    assert media_router["healthcheck"] == {
        "test": [
            "CMD",
            "python",
            "-c",
            (
                "import urllib.request; "
                "urllib.request.urlopen('http://127.0.0.1:8080/health', timeout=3)"
            ),
        ],
        "interval": "20s",
        "timeout": "5s",
        "retries": 5,
        "start_period": "10s",
    }


def test_standalone_media_router_is_loopback_only_and_unprivileged() -> None:
    config_result = subprocess.run(
        [
            "docker",
            "compose",
            "-f",
            "ai-media-stack/media-router/docker-compose.yml",
            "config",
            "--format",
            "json",
        ],
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert config_result.returncode == 0, config_result.stderr

    media_router = json.loads(config_result.stdout)["services"]["media-router"]
    assert media_router["ports"] == EXPECTED_LOOPBACK_PORT
    _assert_health_router_has_no_host_or_gpu_privileges(media_router)


def test_media_router_image_imports_packaged_application() -> None:
    requirements = (
        PROJECT_ROOT / "ai-media-stack/media-router/requirements.txt"
    ).read_text()
    classifier = PROJECT_ROOT / "ai-media-stack/media-router/app/classifier.py"
    assert "httpx" not in requirements
    assert not classifier.exists()

    build_result = subprocess.run(
        [
            "docker",
            "build",
            "--tag",
            "ai-os-media-router-contract-test",
            "ai-media-stack/media-router",
        ],
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert build_result.returncode == 0, build_result.stderr

    asgi_check = """
import asyncio
import importlib.util
import json
from pathlib import Path

import router


async def check_health():
    messages = []

    async def receive():
        return {"type": "http.request", "body": b"", "more_body": False}

    async def send(message):
        messages.append(message)

    scope = {
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": "GET",
        "scheme": "http",
        "path": "/health",
        "raw_path": b"/health",
        "query_string": b"",
        "root_path": "",
        "headers": [],
        "client": ("127.0.0.1", 1234),
        "server": ("127.0.0.1", 8080),
    }
    await router.app(scope, receive, send)

    response_start = next(
        message for message in messages if message["type"] == "http.response.start"
    )
    response_body = b"".join(
        message.get("body", b"")
        for message in messages
        if message["type"] == "http.response.body"
    )
    assert response_start["status"] == 200
    assert json.loads(response_body) == {"status": "ok"}


assert router.health() == {"status": "ok"}
assert {route.path for route in router.app.routes} == {"/health"}
assert importlib.util.find_spec("httpx") is None
assert not Path("/app/classifier.py").exists()
asyncio.run(check_health())
"""

    import_result = subprocess.run(
        [
            "docker",
            "run",
            "--rm",
            "--entrypoint",
            "python",
            "ai-os-media-router-contract-test",
            "-c",
            asgi_check,
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert import_result.returncode == 0, import_result.stderr
