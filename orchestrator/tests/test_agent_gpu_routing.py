"""Agent endpoints acquire the lane selected by the agent's model."""

from contextlib import contextmanager
from types import SimpleNamespace

from fastapi.testclient import TestClient

import main


client = TestClient(main.app, raise_server_exceptions=False)


class FakeAgent:
    def __init__(self, model_name, events):
        self.model = SimpleNamespace(model_name=model_name)
        self._events = events

    async def run(self, value):
        self._events.append(("run", value))
        return SimpleNamespace(output="ok")


def _exercise(monkeypatch, model_name):
    events = []
    agent = FakeAgent(model_name, events)

    @contextmanager
    def acquire(lane):
        events.append(("enter", lane))
        yield
        events.append(("exit", lane))

    monkeypatch.setitem(main.AGENTS, "lane-test", agent)
    monkeypatch.setattr(main.gpu, "acquire", acquire)
    monkeypatch.setattr(main, "record_turn", lambda **kwargs: None)

    response = client.post("/v1/agents/lane-test/run", json={"input": "hello"})
    return response, events


def test_hermes_agent_runs_inside_hermes_lane(monkeypatch):
    response, events = _exercise(monkeypatch, "local-hermes")
    assert response.status_code == 200
    assert events == [("enter", "HERMES"), ("run", "hello"), ("exit", "HERMES")]


def test_cpu_agent_runs_inside_cpu_lane(monkeypatch):
    response, events = _exercise(monkeypatch, "local-llm")
    assert response.status_code == 200
    assert events == [("enter", "CPU"), ("run", "hello"), ("exit", "CPU")]
