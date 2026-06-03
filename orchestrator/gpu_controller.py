import os
import subprocess
import threading
import time
import urllib.request
from contextlib import contextmanager


class GPUTrafficController:
    """Serializes heavy-VRAM service access on a single-GPU host.

    `acquire(lane)` holds an RLock across the entire call: while one request
    is using a lane, no concurrent request can evict the underlying service.
    Switching lanes waits for the target service's readiness endpoint to
    return 200, so a request never proceeds against a half-loaded model.
    """

    def __init__(self):
        self.mode = os.getenv("GPU_CONTROLLER_MODE", "exclusive")
        self.active = None  # "LLM" or "VISION"
        self._lock = threading.RLock()

    def _docker(self, args):
        return subprocess.run(
            ["docker"] + args,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )

    def _start(self, container):
        print(f"[GPU] Starting {container}", flush=True)
        self._docker(["start", container])

    def _stop(self, container):
        print(f"[GPU] Stopping {container}", flush=True)
        self._docker(["stop", container])

    def _wait_ready(self, label: str, url: str, timeout: int) -> bool:
        """Poll `url` until 200 or timeout. Returns True iff ready."""
        deadline = time.time() + timeout
        attempt = 0
        while time.time() < deadline:
            attempt += 1
            try:
                with urllib.request.urlopen(url, timeout=3) as r:
                    if r.status == 200:
                        print(f"[GPU] {label} ready after {attempt} polls", flush=True)
                        return True
            except Exception:
                pass
            time.sleep(2)
        print(f"[GPU] {label} not ready after {timeout}s", flush=True)
        return False

    def switch_to_llm(self):
        if self.active == "LLM":
            return
        self._stop("ai-vision")
        self._start("ai-ollama")
        self._start("ai-hermes-vllm")
        self._wait_ready(
            "ai-ollama",
            "http://ai-ollama:11434/api/tags",
            int(os.getenv("GPU_LLM_READY_TIMEOUT_SEC", "120")),
        )
        self._wait_ready(
            "ai-hermes-vllm",
            "http://ai-hermes-vllm:8000/v1/models",
            int(os.getenv("GPU_HERMES_READY_TIMEOUT_SEC", "120")),
        )
        self.active = "LLM"

    def switch_to_vision(self):
        if self.active == "VISION":
            return
        self._stop("ai-ollama")
        self._stop("ai-hermes-vllm")
        self._start("ai-vision")
        self._wait_ready(
            "ai-vision",
            "http://ai-vision:8000/v1/models",
            int(os.getenv("GPU_VISION_READY_TIMEOUT_SEC", "300")),
        )
        self.active = "VISION"

    @contextmanager
    def acquire(self, target):
        if self.mode != "exclusive":
            yield
            return

        # Hold the lock across the yield so a sibling request can't evict
        # the service while this call is in flight.
        with self._lock:
            if target == "LLM":
                self.switch_to_llm()
            elif target == "VISION":
                self.switch_to_vision()
            yield
