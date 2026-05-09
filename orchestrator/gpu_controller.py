import os
import subprocess
import time
from contextlib import contextmanager


class GPUTrafficController:

    def __init__(self):
        self.mode = os.getenv("GPU_CONTROLLER_MODE", "exclusive")
        self.active = None  # "LLM" or "VISION"

    def _docker(self, args):
        return subprocess.run(
            ["docker"] + args,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True
        )

    def _start(self, container):
        print(f"[GPU] Starting {container}")
        self._docker(["start", container])

    def _stop(self, container):
        print(f"[GPU] Stopping {container}")
        self._docker(["stop", container])

    def switch_to_llm(self):
        if self.active == "LLM":
            return

        self._stop("ai-vision")
        time.sleep(3)
        self._start("ai-ollama")
        self.active = "LLM"

    def switch_to_vision(self):
        if self.active == "VISION":
            return

        self._stop("ai-ollama")
        time.sleep(3)
        self._start("ai-vision")
        self.active = "VISION"

    @contextmanager
    def acquire(self, target):
        if self.mode != "exclusive":
            yield
            return

        if target == "LLM":
            self.switch_to_llm()
        elif target == "VISION":
            self.switch_to_vision()

        yield
