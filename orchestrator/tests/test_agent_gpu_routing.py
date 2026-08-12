"""Agent endpoints acquire the lane selected by the agent's model."""

from contextlib import contextmanager
import importlib.util
from pathlib import Path
import sys
from types import ModuleType
from types import SimpleNamespace

from fastapi.testclient import TestClient
import pytest


@pytest.fixture
def orchestrator_main(monkeypatch):
    """Load main with inert import-time runtime dependencies."""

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
        def acquire(self, _lane):
            raise AssertionError("test must replace the inert GPU acquire method")

    gpu_controller.GPUTrafficController = InertGPUController

    monkeypatch.setitem(sys.modules, "memory", memory)
    monkeypatch.setitem(sys.modules, "gpu_controller", gpu_controller)

    module_name = "agent_gpu_routing_main"
    main_path = Path(__file__).resolve().parents[1] / "main.py"
    spec = importlib.util.spec_from_file_location(module_name, main_path)
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, module_name, module)
    spec.loader.exec_module(module)

    assert isinstance(module.gpu, InertGPUController)
    assert not hasattr(module.gpu, "_reaper_thread")
    return module


class FakeAgent:
    def __init__(self, model_name, events):
        self.model = SimpleNamespace(model_name=model_name)
        self._events = events

    async def run(self, value):
        self._events.append(("run", value))
        return SimpleNamespace(output="ok")


def _exercise(monkeypatch, orchestrator_main, model_name):
    events = []
    agent = FakeAgent(model_name, events)

    @contextmanager
    def acquire(lane):
        events.append(("enter", lane))
        yield
        events.append(("exit", lane))

    monkeypatch.setitem(orchestrator_main.AGENTS, "lane-test", agent)
    monkeypatch.setattr(orchestrator_main.gpu, "acquire", acquire)
    monkeypatch.setattr(orchestrator_main, "record_turn", lambda **kwargs: None)

    client = TestClient(orchestrator_main.app, raise_server_exceptions=False)
    response = client.post("/v1/agents/lane-test/run", json={"input": "hello"})
    return response, events


def test_hermes_agent_runs_inside_hermes_lane(monkeypatch, orchestrator_main):
    response, events = _exercise(monkeypatch, orchestrator_main, "local-hermes")
    assert response.status_code == 200
    assert events == [("enter", "HERMES"), ("run", "hello"), ("exit", "HERMES")]


def test_cpu_agent_runs_inside_cpu_lane(monkeypatch, orchestrator_main):
    response, events = _exercise(monkeypatch, orchestrator_main, "local-llm")
    assert response.status_code == 200
    assert events == [("enter", "CPU"), ("run", "hello"), ("exit", "CPU")]
