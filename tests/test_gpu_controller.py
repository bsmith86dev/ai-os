import subprocess
import sys
import threading
from contextlib import contextmanager
from pathlib import Path

import pytest


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
ORCHESTRATOR_ROOT = REPOSITORY_ROOT / "orchestrator"
sys.path[:0] = [str(ORCHESTRATOR_ROOT), str(REPOSITORY_ROOT)]

from gpu_controller import GPUTrafficController
import gpu_controller as gpu_controller_module


class RecordingController(GPUTrafficController):
    """Controller test double that preserves switching behavior without Docker."""

    def __init__(self, *, mode="exclusive", ready=True, fail_start=None):
        self.mode = mode
        self.active = None
        self._lock = threading.RLock()
        self.events = []
        self.ready = ready
        self.fail_start = fail_start
        self._leases = {}
        self._next_fencing_token = 0

    def _docker(self, args):
        event = tuple(args)
        self.events.append(event)
        failed = args[0] == "start" and args[1] == self.fail_start
        return subprocess.CompletedProcess(
            args=["docker", *args], returncode=int(failed), stdout="",
            stderr="recorded failure" if failed else "",
        )

    def _ping(self, url):
        return False

    def _wait_ready(self, label, url, timeout):
        self.events.append(("wait", label, url, timeout))
        return self.ready


@contextmanager
def acquiring(controller, lane):
    with controller.acquire(lane):
        yield


def test_acquire_cpu_has_no_controller_events():
    controller = RecordingController()

    with acquiring(controller, "CPU"):
        pass

    assert controller.events == []


def test_acquire_unknown_lane_raises_value_error():
    controller = RecordingController()

    with pytest.raises(ValueError, match="unknown lane: UNKNOWN"):
        with acquiring(controller, "UNKNOWN"):
            pass


@pytest.mark.parametrize(
    ("lane", "events"),
    [
        ("HERMES", [
            ("stop", "ai-code-vllm"), ("stop", "ai-vision"),
            ("stop", "ai-comfyui"), ("stop", "hunyuanvideo"),
            ("stop", "ai-tts-clone"), ("start", "ai-hermes-vllm"),
            ("wait", "ai-hermes-vllm", "http://ai-hermes-vllm:8000/v1/models", 120),
        ]),
        ("CODER", [
            ("stop", "ai-hermes-vllm"), ("stop", "ai-vision"),
            ("stop", "ai-comfyui"), ("stop", "hunyuanvideo"),
            ("stop", "ai-tts-clone"), ("start", "ai-code-vllm"),
            ("wait", "ai-code-vllm", "http://ai-code-vllm:8000/v1/models", 1200),
        ]),
        ("VISION", [
            ("stop", "ai-hermes-vllm"), ("stop", "ai-code-vllm"),
            ("stop", "ai-comfyui"), ("stop", "hunyuanvideo"),
            ("stop", "ai-tts-clone"), ("start", "ai-vision"),
            ("wait", "ai-vision", "http://ai-vision:8000/v1/models", 300),
        ]),
        ("IMAGEGEN", [
            ("stop", "ai-hermes-vllm"), ("stop", "ai-code-vllm"),
            ("stop", "ai-vision"), ("stop", "hunyuanvideo"),
            ("stop", "ai-tts-clone"), ("start", "ai-comfyui"),
            ("wait", "ai-comfyui", "http://ai-comfyui:8188/", 120),
        ]),
    ],
)
def test_acquire_heavy_lane_exclusively_starts_its_target(lane, events):
    controller = RecordingController()

    with acquiring(controller, lane):
        pass

    assert controller.events == events
    assert controller.active == lane


@pytest.mark.parametrize("lane", ["HERMES", "CODER", "VISION", "IMAGEGEN"])
def test_heavy_lanes_never_control_ollama_or_detection(lane):
    controller = RecordingController()

    with acquiring(controller, lane):
        pass

    assert all(event[1] not in {"ai-ollama", "ai-detect"} for event in controller.events if event[0] != "wait")


def test_failed_target_start_reports_launcher_hint_and_leaves_no_active_lane():
    controller = RecordingController(fail_start="ai-code-vllm")

    with pytest.raises(RuntimeError, match=r"ai-code-vllm.*\./ai-stack coder"):
        with acquiring(controller, "CODER"):
            pass

    assert controller.active is None


def test_readiness_failure_leaves_no_active_lane():
    controller = RecordingController(ready=False)

    with pytest.raises(RuntimeError, match="ai-vision"):
        with acquiring(controller, "VISION"):
            pass

    assert controller.active is None


@pytest.mark.parametrize("lane", ["HERMES", "CODER", "VISION", "IMAGEGEN"])
def test_lease_acquire_accepts_each_heavy_lane(lane):
    controller = RecordingController()

    lease = controller.lease_acquire(lane, "worker", 30)

    assert lease["fencing_token"] == 0
    assert controller.active == lane
    assert controller._leases[lease["lease_id"]]["lane"] == lane


@pytest.mark.parametrize("lane", ["CPU", "UNKNOWN"])
def test_lease_acquire_rejects_non_heavy_lanes(lane):
    controller = RecordingController()

    with pytest.raises(ValueError, match=rf"unknown lane: {lane}"):
        controller.lease_acquire(lane, "worker", 30)


def test_non_exclusive_acquire_rejects_unknown_lane():
    controller = RecordingController(mode="shared")

    with pytest.raises(ValueError, match="unknown lane: UNKNOWN"):
        with acquiring(controller, "UNKNOWN"):
            pass


@pytest.mark.parametrize("lane", ["CPU", "UNKNOWN"])
def test_non_exclusive_lease_acquire_rejects_non_heavy_lane(lane):
    controller = RecordingController(mode="shared")

    with pytest.raises(ValueError, match=rf"unknown lane: {lane}"):
        controller.lease_acquire(lane, "worker", 30)


@pytest.mark.parametrize("lane", ["CPU", "HERMES", "CODER", "VISION", "IMAGEGEN"])
def test_non_exclusive_acquire_valid_lane_is_noop(lane):
    controller = RecordingController(mode="shared")

    with acquiring(controller, lane):
        pass

    assert controller.events == []


@pytest.mark.parametrize("lane", ["HERMES", "CODER", "VISION", "IMAGEGEN"])
def test_non_exclusive_lease_acquire_heavy_lane_returns_noop_without_events(lane):
    controller = RecordingController(mode="shared")

    lease = controller.lease_acquire(lane, "worker", 30)

    assert lease == {"lease_id": "noop", "fencing_token": 0}
    assert controller.events == []


def test_lease_status_is_read_only_and_expiry_aware(monkeypatch):
    controller = RecordingController()
    controller._leases["lease-1"] = {
        "lane": "IMAGEGEN",
        "holder": "worker",
        "fencing_token": 7,
        "acquired_at": 90.0,
        "ttl": 10,
        "last_heartbeat": 100.0,
    }
    monkeypatch.setattr(gpu_controller_module.time, "time", lambda: 105.0)

    assert controller.lease_is_valid("lease-1") is True
    assert controller.lease_is_valid("lease-1") is True
    assert controller._leases["lease-1"]["last_heartbeat"] == 100.0

    monkeypatch.setattr(gpu_controller_module.time, "time", lambda: 110.01)

    assert controller.lease_is_valid("lease-1") is False
    assert "lease-1" in controller._leases
    assert controller._leases["lease-1"]["last_heartbeat"] == 100.0
    assert controller.lease_is_valid("missing") is False


def test_heartbeat_removes_expired_lease_without_refreshing_it(monkeypatch):
    controller = RecordingController()
    controller._leases["expired-lease"] = {
        "lane": "IMAGEGEN",
        "holder": "worker",
        "fencing_token": 8,
        "acquired_at": 90.0,
        "ttl": 10,
        "last_heartbeat": 100.0,
    }
    monkeypatch.setattr(gpu_controller_module.time, "time", lambda: 110.01)

    assert controller.lease_is_valid("expired-lease") is False
    assert controller.lease_heartbeat("expired-lease") is False
    assert "expired-lease" not in controller._leases
    assert controller.lease_is_valid("expired-lease") is False


def test_internal_lease_status_endpoint_uses_read_only_controller_check(monkeypatch):
    import main as orchestrator_main

    class StatusController:
        def __init__(self):
            self.calls = []

        def lease_is_valid(self, lease_id):
            self.calls.append(lease_id)
            return lease_id == "valid-lease"

    controller = StatusController()
    monkeypatch.setattr(orchestrator_main, "gpu", controller)

    valid = orchestrator_main.status_gpu_lease(
        orchestrator_main.GPUHeartbeatRequest(lease_id="valid-lease")
    )
    missing = orchestrator_main.status_gpu_lease(
        orchestrator_main.GPUHeartbeatRequest(lease_id="missing")
    )

    assert valid == {"valid": True}
    assert missing == {"valid": False}
    assert controller.calls == ["valid-lease", "missing"]
    assert any(
        route.path == "/internal/gpu/lease-status"
        and "POST" in route.methods
        for route in orchestrator_main.app.routes
    )
