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
        # 120s was too tight for a cold boot on this host: loading the 5
        # Qwen3-8B BF16 safetensors shards plus CUDA graph compilation
        # measured ~3-4 minutes end to end (see the content-pipeline
        # runtime checkpoint that surfaced this). 300s gives real margin
        # without approaching CODER's much larger model's 1200s budget.
        "HERMES": ("ai-hermes-vllm", "http://ai-hermes-vllm:8000/v1/models",
                   "GPU_HERMES_READY_TIMEOUT_SEC", 300),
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

        # Generation-safe idle shutdown (see _schedule_idle_stop_locked).
        self._generation_token = 0
        self._idle_timer = None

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

            if lane == "IMAGEGEN":
                # A new generation lease invalidates any pending idle-stop
                # timer scheduled after the previous one was released.
                self._generation_token += 1
                if self._idle_timer is not None:
                    self._idle_timer.cancel()
                    self._idle_timer = None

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
                self._on_lease_removed_locked(lease["lane"])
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
            self._on_lease_removed_locked(lease["lane"])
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
                        self._on_lease_removed_locked(lease["lane"])
            except Exception as e:
                print(f"[GPU] Reaper error: {e}", flush=True)

    # ------------------------------------------------------------------
    # Generation-safe idle GPU shutdown — call only while holding
    # self._lock. A new IMAGEGEN lease bumps _generation_token and
    # cancels any pending timer (see lease_acquire); once the last
    # IMAGEGEN lease disappears (explicit release, heartbeat expiry, or
    # reaper reclamation) a timer is scheduled to stop ComfyUI after
    # GPU_GEN_IDLE_STOP_SEC seconds. The callback re-checks the token,
    # lease count, and active lane so a stale timer — one that fired
    # after a newer generation already started — can never touch GPU
    # state, even if `cancel()` lost the race with the timer thread.
    # ------------------------------------------------------------------

    def _count_imagegen_leases(self):
        return sum(1 for lease in self._leases.values() if lease["lane"] == "IMAGEGEN")

    def _on_lease_removed_locked(self, lane):
        if lane == "IMAGEGEN" and self._count_imagegen_leases() == 0:
            self._schedule_idle_stop_locked()

    def _schedule_idle_stop_locked(self):
        if self._idle_timer is not None:
            self._idle_timer.cancel()
            self._idle_timer = None
        idle_sec = int(os.getenv("GPU_GEN_IDLE_STOP_SEC", "120"))
        if idle_sec <= 0:
            return
        token = self._generation_token
        timer = self._make_timer(idle_sec, lambda: self._idle_stop_callback(token))
        self._idle_timer = timer
        timer.start()

    def _idle_stop_callback(self, token):
        with self._lock:
            if token != self._generation_token:
                return
            if self._count_imagegen_leases() > 0:
                return
            if self.active != "IMAGEGEN":
                return
            self._stop("ai-comfyui")
            self.active = None

    def _make_timer(self, interval, callback):
        timer = threading.Timer(interval, callback)
        timer.daemon = True
        return timer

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

    def _stop_interactive_proxy(self):
        state = self._docker([
            "inspect", "--format", "{{.State.Running}}", "ai-comfyui-local-access"
        ])
        if state.returncode != 0:
            if "no such" in state.stderr.lower():
                return
            raise RuntimeError("failed to inspect interactive ComfyUI proxy")
        if state.stdout.strip() != "true":
            return
        print("[GPU] Stopping ai-comfyui-local-access", flush=True)
        result = self._docker(["stop", "ai-comfyui-local-access"])
        if result.returncode != 0:
            raise RuntimeError("failed to stop interactive ComfyUI proxy")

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

        if lane == "IMAGEGEN":
            self._stop_interactive_proxy()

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
