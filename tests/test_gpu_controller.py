import importlib.util
import subprocess
import sys
import threading
from contextlib import contextmanager
from pathlib import Path
from types import ModuleType

import pytest


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
ORCHESTRATOR_ROOT = REPOSITORY_ROOT / "orchestrator"
sys.path[:0] = [str(ORCHESTRATOR_ROOT), str(REPOSITORY_ROOT)]

from gpu_controller import GPUTrafficController
import gpu_controller as gpu_controller_module


class FakeTimer:
    """Deterministic stand-in for threading.Timer.

    `fire()` always invokes the callback, even if `cancel()` was already
    called — real `threading.Timer.cancel()` cannot guarantee a race-free
    stop once the timer has started running, so the controller's own
    generation-token guard (not this double) is what tests are proving.
    """

    def __init__(self, interval, callback):
        self.interval = interval
        self.callback = callback
        self.cancelled = False
        self.started = False

    def start(self):
        self.started = True

    def cancel(self):
        self.cancelled = True

    def fire(self):
        self.callback()


class RecordingController(GPUTrafficController):
    """Controller test double that preserves switching behavior without Docker."""

    def __init__(self, *, mode="exclusive", ready=True, fail_start=None, fail_stop=None, fail_inspect=False):
        self.mode = mode
        self.active = None
        self._lock = threading.RLock()
        self.events = []
        self.ready = ready
        self.fail_start = fail_start
        self.fail_stop = fail_stop
        self.fail_inspect = fail_inspect
        self._leases = {}
        self._next_fencing_token = 0
        self._generation_token = 0
        self._idle_timer = None
        self.timers = []

    def _make_timer(self, interval, callback):
        timer = FakeTimer(interval, callback)
        self.timers.append(timer)
        return timer

    def _docker(self, args):
        event = tuple(args)
        self.events.append(event)
        failed = (
            args[0] == "start" and args[1] == self.fail_start
        ) or (
            args[0] == "stop" and args[1] == self.fail_stop
        )
        failed = failed or (args[0] == "inspect" and self.fail_inspect)
        stdout = "true\n" if args[0] == "inspect" else ""
        return subprocess.CompletedProcess(
            args=["docker", *args], returncode=int(failed), stdout=stdout,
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
            ("wait", "ai-hermes-vllm", "http://ai-hermes-vllm:8000/v1/models", 300),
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
            ("inspect", "--format", "{{.State.Running}}", "ai-comfyui-local-access"),
            ("stop", "ai-comfyui-local-access"),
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


def test_imagegen_refuses_to_start_when_interactive_proxy_cannot_stop():
    controller = RecordingController(fail_stop="ai-comfyui-local-access")

    with pytest.raises(RuntimeError, match="interactive ComfyUI proxy"):
        with acquiring(controller, "IMAGEGEN"):
            pass

    assert controller.events == [
        ("inspect", "--format", "{{.State.Running}}", "ai-comfyui-local-access"),
        ("stop", "ai-comfyui-local-access"),
    ]
    assert controller.active is None


def test_imagegen_fails_closed_when_proxy_state_cannot_be_inspected():
    controller = RecordingController(fail_inspect=True)
    with pytest.raises(RuntimeError, match="inspect interactive ComfyUI proxy"):
        with acquiring(controller, "IMAGEGEN"):
            pass
    assert controller.active is None


def test_healthy_same_lane_imagegen_stops_proxy_before_early_return():
    controller = RecordingController()
    controller.active = "IMAGEGEN"
    controller._ping = lambda _url: True

    with acquiring(controller, "IMAGEGEN"):
        pass

    assert controller.events == [
        ("inspect", "--format", "{{.State.Running}}", "ai-comfyui-local-access"),
        ("stop", "ai-comfyui-local-access"),
    ]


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


def _load_orchestrator_main_with_inert_runtime_dependencies(monkeypatch):
    memory = ModuleType("memory")
    for name in (
        "init_qdrant",
        "log_event",
        "recent_turns",
        "record_turn",
        "run_fusion",
        "tail_events",
        "write_memory",
    ):
        setattr(memory, name, lambda *args, **kwargs: None)

    gpu_controller = ModuleType("gpu_controller")

    class InertGPUController:
        pass

    gpu_controller.GPUTrafficController = InertGPUController

    monkeypatch.setitem(sys.modules, "memory", memory)
    monkeypatch.setitem(sys.modules, "gpu_controller", gpu_controller)

    module_name = "gpu_controller_endpoint_main"
    main_path = ORCHESTRATOR_ROOT / "main.py"
    spec = importlib.util.spec_from_file_location(module_name, main_path)
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, module_name, module)
    spec.loader.exec_module(module)

    assert module.init_qdrant is memory.init_qdrant
    assert isinstance(module.gpu, InertGPUController)
    assert not hasattr(module.gpu, "_reaper_thread")
    return module


def test_internal_lease_status_endpoint_uses_read_only_controller_check(monkeypatch):
    orchestrator_main = _load_orchestrator_main_with_inert_runtime_dependencies(
        monkeypatch
    )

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


# ----------------------------------------------------------------------
# Task 5: generation-safe idle GPU shutdown.
# ----------------------------------------------------------------------


def test_releasing_final_imagegen_lease_schedules_idle_stop(monkeypatch):
    monkeypatch.delenv("GPU_GEN_IDLE_STOP_SEC", raising=False)
    controller = RecordingController()
    grant = controller.lease_acquire("IMAGEGEN", "worker-1", 60)

    controller.lease_release(grant["lease_id"], grant["fencing_token"])

    assert len(controller.timers) == 1
    assert controller.timers[0].interval == 120
    assert controller.timers[0].started


def test_new_imagegen_acquisition_cancels_pending_timer():
    controller = RecordingController()
    grant1 = controller.lease_acquire("IMAGEGEN", "worker-1", 60)
    controller.lease_release(grant1["lease_id"], grant1["fencing_token"])
    pending_timer = controller.timers[-1]
    assert not pending_timer.cancelled

    controller.lease_acquire("IMAGEGEN", "worker-2", 60)

    assert pending_timer.cancelled


def test_stale_timer_cannot_stop_comfyui_after_new_generation():
    controller = RecordingController()
    grant1 = controller.lease_acquire("IMAGEGEN", "worker-1", 60)
    controller.lease_release(grant1["lease_id"], grant1["fencing_token"])
    stale_timer = controller.timers[-1]

    controller.lease_acquire("IMAGEGEN", "worker-2", 60)
    controller.events.clear()

    stale_timer.fire()

    assert controller.events == []
    assert controller.active == "IMAGEGEN"


def test_multiple_imagegen_leases_delay_scheduling_until_last_release():
    controller = RecordingController()
    grant1 = controller.lease_acquire("IMAGEGEN", "worker-1", 60)
    grant2 = controller.lease_acquire("IMAGEGEN", "worker-2", 60)

    controller.lease_release(grant1["lease_id"], grant1["fencing_token"])
    assert controller.timers == []

    controller.lease_release(grant2["lease_id"], grant2["fencing_token"])
    assert len(controller.timers) == 1


def test_expired_lease_reclamation_schedules_idle_stop_like_release(monkeypatch):
    controller = RecordingController()
    grant = controller.lease_acquire("IMAGEGEN", "worker-1", 10)
    controller._leases[grant["lease_id"]]["last_heartbeat"] = 100.0
    monkeypatch.setattr(gpu_controller_module.time, "time", lambda: 111.0)

    assert controller.lease_heartbeat(grant["lease_id"]) is False

    assert grant["lease_id"] not in controller._leases
    assert len(controller.timers) == 1


@pytest.mark.parametrize("lane", ["HERMES", "CODER", "VISION"])
def test_non_imagegen_release_never_schedules_idle_stop(lane):
    controller = RecordingController()
    grant = controller.lease_acquire(lane, "worker-1", 60)

    controller.lease_release(grant["lease_id"], grant["fencing_token"])

    assert controller.timers == []


def test_idle_stop_callback_stops_only_comfyui_and_clears_active():
    controller = RecordingController()
    grant = controller.lease_acquire("IMAGEGEN", "worker-1", 60)
    controller.lease_release(grant["lease_id"], grant["fencing_token"])
    timer = controller.timers[-1]
    controller.events.clear()

    timer.fire()

    assert controller.events == [("stop", "ai-comfyui")]
    assert controller.active is None


def test_idle_stop_callback_noop_if_active_lane_changed():
    controller = RecordingController()
    grant = controller.lease_acquire("IMAGEGEN", "worker-1", 60)
    controller.lease_release(grant["lease_id"], grant["fencing_token"])
    timer = controller.timers[-1]

    controller.lease_acquire("HERMES", "worker-2", 60)
    controller.events.clear()

    timer.fire()

    assert controller.events == []
    assert controller.active == "HERMES"


def test_idle_stop_disabled_when_env_var_is_zero(monkeypatch):
    monkeypatch.setenv("GPU_GEN_IDLE_STOP_SEC", "0")
    controller = RecordingController()
    grant = controller.lease_acquire("IMAGEGEN", "worker-1", 60)

    controller.lease_release(grant["lease_id"], grant["fencing_token"])

    assert controller.timers == []


def test_idle_stop_honors_custom_env_interval(monkeypatch):
    monkeypatch.setenv("GPU_GEN_IDLE_STOP_SEC", "45")
    controller = RecordingController()
    grant = controller.lease_acquire("IMAGEGEN", "worker-1", 60)

    controller.lease_release(grant["lease_id"], grant["fencing_token"])

    assert controller.timers[0].interval == 45
