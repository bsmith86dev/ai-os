import os
import subprocess
import threading
import time
import uuid
import urllib.request
from contextlib import contextmanager


class GPUTrafficController:
    """Serializes heavy-VRAM service access on a single-GPU host.

    Four mutually exclusive lanes:

      LLM       hermes-vllm + ollama + detect  (default)
                hermes-vllm gets ~20 GB; ollama gets the remaining ~11 GB.
                Fits: hermes3:8b, qwen2.5:14b.

      VISION    ai-vision (Qwen2.5-VL-7B vLLM) + detect
                Full GPU for the vision model. Ollama and hermes-vllm stopped.

      CODER     ollama only — hermes-vllm evicted so large models get the full GPU.
                Fits: gpt-oss:20b, deepseek-r1:32b, qwen3-vl:30b, qwen3-coder-next.

      IMAGEGEN  comfyui only — everything evicted.
                ComfyUI gets the full GPU for SD/SDXL/Flux workflows.

    `acquire(lane)` holds an RLock across the entire call so a concurrent
    request can't evict the underlying service mid-flight.
    """

    def __init__(self):
        self.mode = os.getenv("GPU_CONTROLLER_MODE", "exclusive")
        self.active = None
        self._lock = threading.RLock()

        # Lease state machine (for remote workers via /internal/gpu/*).
        self._leases = {}  # lease_id -> {lane, holder, fencing_token, acquired_at, ttl, last_heartbeat}
        self._next_fencing_token = 0
        self._reaper_thread = threading.Thread(target=self._reaper_loop, daemon=True)
        self._reaper_thread.start()

    # ------------------------------------------------------------------
    # Lease API for remote workers (stateless execution containers).
    # ------------------------------------------------------------------

    def lease_acquire(self, lane: str, holder: str, ttl: int) -> dict:
        """Allocate a GPU lease to a remote worker. Returns {lease_id, fencing_token}."""
        if self.mode != "exclusive":
            return {"lease_id": "noop", "fencing_token": 0}

        with self._lock:
            # Switch the GPU lane.
            if lane == "LLM":
                self.switch_to_llm()
            elif lane == "VISION":
                self.switch_to_vision()
            elif lane == "CODER":
                self.switch_to_coder()
            elif lane == "IMAGEGEN":
                self.switch_to_imagegen()
            else:
                raise ValueError(f"unknown lane: {lane}")

            # Allocate a lease.
            lease_id = str(uuid.uuid4())
            fencing_token = self._next_fencing_token
            self._next_fencing_token += 1

            self._leases[lease_id] = {
                "lane": lane,
                "holder": holder,
                "fencing_token": fencing_token,
                "acquired_at": time.time(),
                "ttl": ttl,
                "last_heartbeat": time.time(),
            }
            print(f"[GPU] Lease granted: {lease_id} to {holder} on {lane}", flush=True)
            return {"lease_id": lease_id, "fencing_token": fencing_token}

    def lease_heartbeat(self, lease_id: str) -> bool:
        """Refresh a lease's heartbeat. Returns True iff the lease is still valid."""
        with self._lock:
            if lease_id not in self._leases:
                return False
            self._leases[lease_id]["last_heartbeat"] = time.time()
            return True

    def lease_release(self, lease_id: str, fencing_token: int) -> bool:
        """Release a lease if the fencing token matches. Returns True iff released."""
        with self._lock:
            if lease_id not in self._leases:
                return False
            lease = self._leases[lease_id]
            if lease["fencing_token"] != fencing_token:
                print(
                    f"[GPU] Lease release rejected: {lease_id} token mismatch "
                    f"(expected {lease['fencing_token']}, got {fencing_token})",
                    flush=True,
                )
                return False
            del self._leases[lease_id]
            print(f"[GPU] Lease released: {lease_id}", flush=True)
            return True

    def _reaper_loop(self):
        """Background thread: reclaim expired leases every 10 seconds."""
        while True:
            time.sleep(10)
            try:
                with self._lock:
                    now = time.time()
                    expired = [
                        lease_id
                        for lease_id, lease in self._leases.items()
                        if now - lease["last_heartbeat"] > lease["ttl"]
                    ]
                    for lease_id in expired:
                        lease = self._leases.pop(lease_id)
                        print(
                            f"[GPU] Lease reclaimed (expired): {lease_id} "
                            f"(held by {lease['holder']})",
                            flush=True,
                        )
            except Exception as e:
                print(f"[GPU] Reaper error: {e}", flush=True)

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

    def _ping(self, url: str) -> bool:
        """Single liveness check - True iff the endpoint replies HTTP 200."""
        try:
            with urllib.request.urlopen(url, timeout=3) as r:
                return r.status == 200
        except Exception:
            return False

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

    # ------------------------------------------------------------------
    # Lane switches — call only while holding self._lock (via acquire()).
    # ------------------------------------------------------------------

    def switch_to_llm(self):
        """LLM lane: hermes-vllm + ollama + detect. Stops vision and comfyui."""
        if self.active == "LLM":
            if (self._ping("http://ai-ollama:11434/api/tags") and
                    self._ping("http://ai-hermes-vllm:8000/v1/models")):
                return
            self.active = None  # containers stopped externally; re-wait
        self._stop("ai-vision")
        self._stop("ai-comfyui")
        self._stop("ai-code-vllm")
        self._stop("ai-tts-clone")
        self._start("ai-ollama")
        self._start("ai-hermes-vllm")
        self._start("ai-detect")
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
        """VISION lane: ai-vision + detect. Stops ollama, hermes-vllm, and comfyui."""
        if self.active == "VISION":
            if self._ping("http://ai-vision:8000/v1/models"):
                return
            self.active = None
        self._stop("ai-ollama")
        self._stop("ai-hermes-vllm")
        self._stop("ai-comfyui")
        self._stop("ai-code-vllm")
        self._stop("ai-tts-clone")
        self._start("ai-vision")
        self._start("ai-detect")
        self._wait_ready(
            "ai-vision",
            "http://ai-vision:8000/v1/models",
            int(os.getenv("GPU_VISION_READY_TIMEOUT_SEC", "300")),
        )
        self.active = "VISION"

    def switch_to_coder(self):
        """CODER lane: ollama only. Evicts hermes-vllm so large models get the full GPU."""
        if self.active == "CODER":
            if self._ping("http://ai-ollama:11434/api/tags"):
                return
            self.active = None
        self._stop("ai-vision")
        self._stop("ai-hermes-vllm")
        self._stop("ai-detect")
        self._stop("ai-comfyui")
        self._stop("ai-code-vllm")
        self._stop("ai-tts-clone")
        self._start("ai-ollama")
        self._wait_ready(
            "ai-ollama",
            "http://ai-ollama:11434/api/tags",
            int(os.getenv("GPU_LLM_READY_TIMEOUT_SEC", "120")),
        )
        self.active = "CODER"

    def switch_to_imagegen(self):
        """IMAGEGEN lane: comfyui only. Evicts all inference services."""
        if self.active == "IMAGEGEN":
            if self._ping("http://ai-comfyui:8188/"):
                return
            self.active = None
        self._stop("ai-ollama")
        self._stop("ai-hermes-vllm")
        self._stop("ai-vision")
        self._stop("ai-detect")
        self._stop("ai-code-vllm")
        self._stop("ai-tts-clone")
        self._start("ai-comfyui")
        self._wait_ready(
            "ai-comfyui",
            "http://ai-comfyui:8188/",
            int(os.getenv("GPU_GEN_READY_TIMEOUT_SEC", "120")),
        )
        self.active = "IMAGEGEN"

    @contextmanager
    def acquire(self, target):
        if self.mode != "exclusive":
            yield
            return

        with self._lock:
            if target == "LLM":
                self.switch_to_llm()
            elif target == "VISION":
                self.switch_to_vision()
            elif target == "CODER":
                self.switch_to_coder()
            elif target == "IMAGEGEN":
                self.switch_to_imagegen()
            yield
