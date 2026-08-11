import asyncio
import contextlib
import inspect
import sys
import threading
from pathlib import Path


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
ORCHESTRATOR_ROOT = REPOSITORY_ROOT / "orchestrator"
sys.path.insert(0, str(REPOSITORY_ROOT))
sys.path.insert(0, str(ORCHESTRATOR_ROOT))

from tests.hermetic_orchestrator import load_hermetic_orchestrator_main


main = load_hermetic_orchestrator_main()


class RecordingGPU:
    def __init__(self, acquired):
        self.acquired = acquired
        self.lanes = []
        self.active_lanes = []

    def acquire(self, lane):
        self.lanes.append(lane)
        self.acquired.set()

        @contextlib.contextmanager
        def acquisition():
            self.active_lanes.append(lane)
            try:
                yield
            finally:
                self.active_lanes.pop()

        return acquisition()


class ControlledBus:
    async def connect(self):
        return None


def test_startup_does_not_acquire_a_gpu_lane(monkeypatch):
    acquired = threading.Event()
    gpu = RecordingGPU(acquired)
    monkeypatch.setattr(main, "gpu", gpu)
    monkeypatch.setattr(main, "init_qdrant", lambda: None)
    monkeypatch.setattr(main, "log_event", lambda *args, **kwargs: None)
    monkeypatch.setattr(main, "bus", ControlledBus())

    asyncio.run(main.startup_event())

    assert not acquired.wait(0.5)
    assert gpu.lanes == []


def test_route_defaults_to_the_cpu_lane():
    assert inspect.signature(main.route).parameters["gpu_lane"].default == "CPU"


def test_attached_image_takes_priority_over_generate_image_phrase(monkeypatch):
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "generate image: describe this"},
                {
                    "type": "image_url",
                    "image_url": {"url": "data:image/png;base64,aW1hZ2U="},
                },
            ],
        }
    ]
    request = main.ChatRequest(model="local-llm", messages=messages, stream=True)
    acquired = threading.Event()
    gpu = RecordingGPU(acquired)
    route_calls = []
    image_generation_calls = []

    def record_route(model, routed_messages, **kwargs):
        route_calls.append((model, routed_messages, kwargs))
        return {"routed": "vision"}

    def record_image_generation(prompt):
        image_generation_calls.append(prompt)
        return {}

    monkeypatch.setattr(main, "gpu", gpu)
    monkeypatch.setattr(main, "route", record_route)
    monkeypatch.setattr(main, "generate_image", record_image_generation)

    response = asyncio.run(
        main._chat_dispatch(request, "generate image: describe this")
    )

    assert response == {"routed": "vision"}
    assert route_calls == [
        (
            "local-vision",
            messages,
            {
                "gpu_lane": "VISION",
                "timeout": 300,
                "stream": True,
                "respond_as": "local-llm",
            },
        )
    ]
    assert image_generation_calls == []
    assert gpu.lanes == []


def test_generate_image_phrase_uses_one_imagegen_acquisition(monkeypatch):
    messages = [{"role": "user", "content": "generate image: sunset"}]
    request = main.ChatRequest(model="local-llm", messages=messages)
    acquired = threading.Event()
    gpu = RecordingGPU(acquired)
    route_calls = []
    image_generation_calls = []

    def record_route(*args, **kwargs):
        route_calls.append((args, kwargs))
        return {"routed": "chat"}

    def record_image_generation(prompt):
        image_generation_calls.append((prompt, list(gpu.active_lanes)))
        return {
            "files": ["sunset.png"],
            "view_urls": ["http://127.0.0.1:8188/view?filename=sunset.png"],
            "workflow": "sd15_txt2img.json",
            "seed": 7,
        }

    monkeypatch.setattr(main, "gpu", gpu)
    monkeypatch.setattr(main, "route", record_route)
    monkeypatch.setattr(main, "generate_image", record_image_generation)

    response = asyncio.run(main._chat_dispatch(request, "generate image: sunset"))

    assert response == main.openai_response(
        "Generated 1 image(s) via sd15_txt2img.json (seed 7): "
        "http://127.0.0.1:8188/view?filename=sunset.png"
    )
    assert image_generation_calls == [("sunset", ["IMAGEGEN"])]
    assert gpu.lanes == ["IMAGEGEN"]
    assert gpu.active_lanes == []
    assert route_calls == []
