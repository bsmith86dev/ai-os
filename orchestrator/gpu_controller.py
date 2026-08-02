import os
import subprocess
import threading
import time
import uuid
import urllib.request
from contextlib import contextmanager


class GPUTrafficController:
    """Serializes heavy-VRAM service access on a single-GPU host.

    Four mutually exclusive heavy-service lanes: HERMES, CODER, VISION, and
    IMAGEGEN. Ollama and detection are CPU-configured and never evicted.

    `acquire(lane)` holds an RLock across the entire call so a concurrent
    request can't evict the underlying service mid-flight.
    """

    LANE_TARGETS = {
        "HERMES": ("ai-hermes-vllm", "http://ai-hermes-vllm:8000/v1/models",
                   "GPU_HERMES_READY_TIMEOUT_SEC", 120),
        "CODER": ("ai-code-vllm", "http://ai-code-vllm:8000/v1/models",
                  "GPU_CODER_READY_TIMEOUT_SEC", 1200),
        "VISION": ("ai-vision", "http://ai-vision:8000/v1/models",
                   "GPU_VISION_READY_TIMEOUT_SEC", 300),
        "IMAGEGEN": ("ai-comfyui", "http://ai-comfyui:8188/",
                     "GPU_GEN_READY_TIMEOUT_SEC", 120),
    }
    HEAVY_CONTAINERS = (
        "ai-hermes-vllm", "ai-code-vllm", "ai-vision", "ai-comfyui",
        "hunyuanvideo", "ai-tts-clone",
    )
    LAUNCHER_COMMANDS = {
        "ai-hermes-vllm": "hermes",
        "ai-code-vllm": "coder",
        "ai-vision": "vision",
        "ai-comfyui": "comfy",
    }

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
        if lane not in self.LANE_TARGETS:
            raise ValueError(f"unknown lane: {lane}")
        if self.mode != "exclusive":
            return {"lease_id": "noop", "fencing_token": 0}

        with self._lock:
            self._switch(lane)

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
            lease = self._leases.get(lease_id)
            if lease is None:
                return False
            now = time.time()
            if now - lease["last_heartbeat"] > lease["ttl"]:
                del self._leases[lease_id]
                return False
            lease["last_heartbeat"] = now
            return True

    def lease_is_valid(self, lease_id: str) -> bool:
        """Check lease existence and TTL without refreshing or mutating it."""
        with self._lock:
            lease = self._leases.get(lease_id)
            if lease is None:
                return False
            return time.time() - lease["last_heartbeat"] <= lease["ttl"]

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
        result = self._docker(["start", container])
        if result.returncode != 0:
            command = self.LAUNCHER_COMMANDS.get(container, container)
            raise RuntimeError(
                f"failed to start {container}; try ./ai-stack {command}"
            )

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

    def _switch(self, lane):
        try:
            target, url, timeout_env, default_timeout = self.LANE_TARGETS[lane]
        except KeyError as exc:
            raise ValueError(f"unknown lane: {lane}") from exc

        if self.active == lane and self._ping(url):
            return

        self.active = None
        for container in self.HEAVY_CONTAINERS:
            if container != target:
                self._stop(container)
        self._start(target)
        timeout = int(os.getenv(timeout_env, str(default_timeout)))
        if not self._wait_ready(target, url, timeout):
            raise RuntimeError(f"{target} did not become ready")
        self.active = lane

    def switch_to_hermes(self):
        self._switch("HERMES")

    def switch_to_coder(self):
        self._switch("CODER")

    def switch_to_vision(self):
        self._switch("VISION")

    def switch_to_imagegen(self):
        self._switch("IMAGEGEN")

    @contextmanager
    def acquire(self, target):
        if target != "CPU" and target not in self.LANE_TARGETS:
            raise ValueError(f"unknown lane: {target}")
        if self.mode != "exclusive":
            yield
            return

        with self._lock:
            if target == "CPU":
                yield
                return
            self._switch(target)
            yield
