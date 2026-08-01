# Selective Service Management Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (- [ ]) syntax for tracking.

**Goal:** Build one canonical launcher and align Compose, n8n, media-router, and GPU-controller behavior so CPU services are safe by default and exactly one heavy RTX 5090 workload runs on demand.

**Architecture:** A top-level Bash launcher owns the complete Docker Compose invocation and explicit service allowlists. Compose supplies local-only access and narrow profiles, while the orchestrator retains the in-process GPU lock but stops auto-starting heavy services and uses explicit CPU, Hermes, coder, vision, and image-generation lanes.

**Tech Stack:** Bash, Docker Compose v5, Docker Engine, Python 3.10+, FastAPI, pytest, unittest, Uvicorn, YAML, Markdown.

## Global Constraints

- Work only inside /home/workbench/ai-os.
- Preserve all existing bind-mounted data, named volumes, credentials, model caches, and working service configuration.
- Never read or print .env values; pass .env only through Docker Compose --env-file.
- Never write to secrets/, data/, models/, or hf-cache/.
- Never run Docker prune, remove volumes, rebuild databases, rotate credentials, or delete data.
- Keep nginx stopped and unchanged; publish n8n and media-router only on 127.0.0.1.
- At most one heavy-VRAM service may be active at a time.
- Do not install host-level software.
- Do not stage, commit, push, or create a pull request.
- Preserve the user's existing edits in compose/gpu.yml, compose/runtime.yml, litellm.config.yaml, and orchestrator/main.py.
- Use test-first red-green cycles for every behavior change.
- End each task with git diff --check, a targeted diff, and a user-readable review checkpoint instead of a commit.

## File Map

- Create ai-stack: canonical operator interface and service lifecycle policy.
- Modify scripts/ai-stack: backward-compatible shim to the top-level launcher.
- Modify Makefile: delegate safe operational targets to the launcher.
- Create tests/test_ai_stack.sh: execute the real launcher against fake external binaries.
- Create tests/test_compose_contract.py: verify resolved mounts, loopback publications, media packaging, and profile exclusivity.
- Modify compose/base.yml: safe n8n publication and local URL defaults.
- Modify compose/runtime.yml: repository-root paths and packaged/profile-gated media-router.
- Modify compose/gpu.yml: remove the aggregate multi-heavy GPU profile without overwriting existing Hermes changes.
- Modify .env.example: remove the misleading n8n port example and document local URL overrides without secret values.
- Create ai-media-stack/media-router/Dockerfile: build dependencies once and copy the intended Python modules.
- Create ai-media-stack/media-router/requirements.txt: pin the three runtime dependencies.
- Modify ai-media-stack/media-router/docker-compose.yml: use the same packaged service and loopback publication.
- Create tests/test_gpu_controller.py: exercise actual lane-switch logic with a recording Docker boundary.
- Modify orchestrator/gpu_controller.py: explicit lanes, checked starts/readiness, and heavy-only eviction.
- Create orchestrator/model_routing.py: one model-to-lane policy shared by chat and voice.
- Create tests/test_model_routing.py: table-driven routing contract.
- Create tests/test_orchestrator_startup.py: prove startup performs no GPU acquisition.
- Modify orchestrator/main.py: remove startup GPU activation and use shared routing.
- Modify orchestrator/tools/imagegen.py: remove the redundant controller and invalid GEN lane.
- Modify litellm.config.yaml: route local-coder to ai-code-vllm while preserving the existing Hermes tuning.
- Modify README.md, docs/GETTING_STARTED.md, and docs/runbook.md: exact lifecycle and troubleshooting commands.

---

### Task 1: Canonical launcher and compatibility entry points

**Files:**
- Create: ai-stack
- Create: tests/test_ai_stack.sh
- Modify: scripts/ai-stack
- Modify: Makefile

**Interfaces:**
- Consumes: Docker Compose, curl, nvidia-smi, the repository .env, and the six canonical Compose files.
- Produces: commands config, status, core, hermes, coder, vision, comfy, voice, media, detect, jobs, gpu-stop, gpu-status, help, plus a compatibility-only compose passthrough used by existing Make targets.

- [ ] **Step 1: Write the failing launcher behavior test**

Create tests/test_ai_stack.sh as an executable Bash test. It must create a temporary bin directory, put fake docker, curl, and nvidia-smi programs first on PATH, run the real top-level launcher, and inspect only the fake command log.

The fake docker records one shell-escaped command per line. It returns success for docker compose version, reports legacy containers as not running for docker inspect, and otherwise returns success:

    #!/usr/bin/env bash
    set -euo pipefail
    printf 'docker' >> "$AI_STACK_TEST_LOG"
    printf ' %q' "$@" >> "$AI_STACK_TEST_LOG"
    printf '\n' >> "$AI_STACK_TEST_LOG"
    if [[ "${1:-}" == "inspect" ]]; then
      printf 'false\n'
    fi

The fake curl records its arguments and exits zero. The fake nvidia-smi records its arguments and prints a deterministic test row.

Add test functions that reset the log, invoke one launcher command, and fail with the full fake log when an expected literal is absent. Cover these observable breaks:

1. config omits the project name, project directory, .env, or any of the six files;
2. core includes nginx, media-router, ai-stt, ai-tts, ai-detect, ai-job-worker, or a heavy service;
3. hermes, coder, vision, and comfy start a wrong or additional heavy target;
4. a GPU start omits --no-deps;
5. voice, media, detect, or jobs starts an unrelated service;
6. gpu-stop issues down, rm, prune, or a volume flag;
7. scripts/ai-stack does not reach the same command behavior.

Use literal expected service lists rather than deriving expectations from launcher constants.

- [ ] **Step 2: Run the launcher test and verify the expected red state**

Run:

    chmod +x tests/test_ai_stack.sh
    bash tests/test_ai_stack.sh

Expected: FAIL because /home/workbench/ai-os/ai-stack does not exist.

- [ ] **Step 3: Implement the top-level launcher**

Create ai-stack with set -euo pipefail. Resolve ROOT_DIR from the launcher's own directory with pwd -P, then declare the full Compose array:

    COMPOSE=(
      docker compose
      --project-name ai-os
      --project-directory "$ROOT_DIR"
      --env-file "$ROOT_DIR/.env"
      -f "$ROOT_DIR/compose/base.yml"
      -f "$ROOT_DIR/compose/runtime.yml"
      -f "$ROOT_DIR/compose/memory.yml"
      -f "$ROOT_DIR/compose/jobs.yml"
      -f "$ROOT_DIR/compose/voice.yml"
      -f "$ROOT_DIR/compose/gpu.yml"
    )

Declare literal arrays:

    CORE_SERVICES=(
      redis postgres qdrant rag-worker n8n portainer
      librechat librechat-mongo ollama ai-litellm ai-orchestrator
      ai-graph-memory ai-causal-engine ai-nats
    )
    GPU_SERVICES=(ai-hermes-vllm ai-code-vllm ai-vision comfyui)
    LEGACY_GPU_CONTAINERS=(hunyuanvideo ai-tts-clone)

Implement these helpers:

    compose() {
      "${COMPOSE[@]}" "$@"
    }

    wait_url() {
      local url="$1" label="$2" timeout="$3"
      local deadline=$((SECONDS + timeout))
      until curl -fsS --max-time 3 "$url" >/dev/null 2>&1; do
        if (( SECONDS >= deadline )); then
          printf '%s\n' "$label did not become ready within ${timeout}s." >&2
          return 1
        fi
        sleep 2
      done
      printf '%s\n' "$label is ready."
    }

    stop_competing_gpu() {
      local keep="$1" service
      for service in "${GPU_SERVICES[@]}"; do
        [[ "$service" == "$keep" ]] || compose stop "$service"
      done
      local container running
      for container in "${LEGACY_GPU_CONTAINERS[@]}"; do
        running="$(docker inspect --format '{{.State.Running}}' "$container" 2>/dev/null || true)"
        [[ "$running" == "true" ]] && docker stop "$container"
      done
    }

    start_gpu() {
      local service="$1" profile="$2" url="$3" label="$4" timeout="$5"
      stop_competing_gpu "$service"
      compose --profile "$profile" up -d --no-deps "$service"
      wait_url "$url" "$label" "$timeout"
    }

Before dispatch, verify .env is a regular file, command -v docker succeeds, and docker compose version succeeds. Do not source or display .env.

Dispatch exact commands:

    config    -> compose config -q
    status    -> compose ps -a
    core      -> compose up -d "${CORE_SERVICES[@]}"
    hermes    -> start_gpu ai-hermes-vllm hermes-gpu http://127.0.0.1:8007/v1/models ai-hermes-vllm 1200
    coder     -> start_gpu ai-code-vllm coder-gpu http://127.0.0.1:8010/v1/models ai-code-vllm 1200
    vision    -> start_gpu ai-vision vision http://127.0.0.1:8002/v1/models ai-vision 1200
    comfy     -> start_gpu comfyui gen http://127.0.0.1:8188/ ai-comfyui 600
    voice     -> compose --profile voice up -d --no-deps ai-stt ai-tts
    media     -> compose --profile media up -d --no-deps media-router
    detect    -> compose --profile detect up -d --no-deps ai-detect
    jobs      -> compose --profile jobs up -d --no-deps ai-job-worker
    gpu-stop  -> compose stop "${GPU_SERVICES[@]}", then stop running legacy competitors
    gpu-status -> compose ps -a "${GPU_SERVICES[@]}", show known legacy states, then nvidia-smi
    compose   -> shift once and pass remaining arguments to compose; omit from primary help

Unknown commands print help to stderr and exit 2. No command uses down, rm, --volumes, or prune.

- [ ] **Step 4: Add the compatibility shim and Makefile delegation**

Replace scripts/ai-stack with:

    #!/usr/bin/env bash
    set -euo pipefail
    SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
    exec "$SCRIPT_DIR/../ai-stack" "$@"

Mark ai-stack, scripts/ai-stack, and tests/test_ai_stack.sh executable.

Set COMPOSE := ./ai-stack compose so existing non-start recipes that retain
Compose subcommands use the canonical six-file project. Replace the start and
GPU recipes with these exact mappings:

```make
config:
	./ai-stack config
up core:
	./ai-stack core
ps status:
	./ai-stack status
hermes coder vision comfy voice media detect jobs gpu-stop gpu-status:
	./ai-stack $@
gaming:
	./ai-stack gpu-stop
ai:
	./ai-stack hermes
```

Keep the existing health endpoint loop, but make its Compose status call use
$(COMPOSE). Define .PHONY entries for config, core, hermes, coder, vision,
comfy, voice, media, detect, jobs, gpu-stop, and gpu-status. Preserve the
existing destructive clean target text but do not execute it.

- [ ] **Step 5: Run the launcher tests to green**

Run:

    bash tests/test_ai_stack.sh
    bash -n ai-stack scripts/ai-stack tests/test_ai_stack.sh

Expected: all launcher assertions pass and all three scripts have valid Bash syntax.

- [ ] **Step 6: Review checkpoint**

Run:

    git diff --check -- ai-stack scripts/ai-stack Makefile tests/test_ai_stack.sh
    git diff -- ai-stack scripts/ai-stack Makefile tests/test_ai_stack.sh

Confirm no unrelated working-tree changes were overwritten. Do not stage or commit.

---

### Task 2: Repository-root mounts and local-only n8n

**Files:**
- Create: tests/test_compose_contract.py
- Modify: compose/base.yml
- Modify: compose/runtime.yml
- Modify: .env.example

**Interfaces:**
- Consumes: the canonical Compose argument contract from Task 1.
- Produces: resolved host paths rooted at /home/workbench/ai-os and n8n at http://127.0.0.1:5678 only.

- [ ] **Step 1: Write failing Compose contract tests for mounts and n8n**

Create tests/test_compose_contract.py. Its compose_config helper runs the actual Docker Compose binary with the canonical project name, project directory, .env, six files, and:

    config --no-interpolate --format json

Capture stdout and parse JSON. Never print the returned environment block.

Add test_resolved_bind_mounts_stay_in_repository_data. Hand-write expected source paths for:

    postgres /var/lib/postgresql/data
      -> /home/workbench/ai-os/data/postgres
    n8n /home/node/.n8n
      -> /home/workbench/ai-os/data/n8n
    ai-litellm /app/config.yaml
      -> /home/workbench/ai-os/litellm.config.yaml
    ai-orchestrator /memory
      -> /home/workbench/ai-os/data/memory
    ai-orchestrator /workflows
      -> /home/workbench/ai-os/comfyui/workflows
    comfyui /comfyui
      -> /home/workbench/ai-os/data/comfyui

Add test_n8n_is_loopback_only_and_advertises_local_defaults. Assert the only published n8n port has host_ip 127.0.0.1, published 5678, and target 5678. Assert the no-interpolation environment contains these default expressions:

    N8N_HOST: ${N8N_HOST:-127.0.0.1}
    N8N_PROTOCOL: ${N8N_PROTOCOL:-http}
    N8N_EDITOR_BASE_URL: ${N8N_EDITOR_BASE_URL:-http://127.0.0.1:5678}
    WEBHOOK_URL: ${N8N_WEBHOOK_URL:-http://127.0.0.1:5678/}

- [ ] **Step 2: Run the two tests and verify the expected failures**

Run:

    python3 -m pytest \
      tests/test_compose_contract.py::test_resolved_bind_mounts_stay_in_repository_data \
      tests/test_compose_contract.py::test_n8n_is_loopback_only_and_advertises_local_defaults \
      -v

Expected: FAIL because ai-litellm resolves outside the repository and n8n has no host publication with hard-coded public host/protocol values.

- [ ] **Step 3: Correct project-root paths and n8n defaults**

In compose/runtime.yml, change only the LiteLLM bind source to:

    - ./litellm.config.yaml:/app/config.yaml:ro

Do not change the user's existing LiteLLM model configuration.

In compose/base.yml, add:

    ports:
      - "127.0.0.1:5678:5678"

Replace the literal n8n identity values with:

    N8N_HOST: ${N8N_HOST:-127.0.0.1}
    N8N_PROTOCOL: ${N8N_PROTOCOL:-http}
    N8N_EDITOR_BASE_URL: ${N8N_EDITOR_BASE_URL:-http://127.0.0.1:5678}
    WEBHOOK_URL: ${N8N_WEBHOOK_URL:-http://127.0.0.1:5678/}

Keep database credentials, volumes, container name, and network unchanged.

In .env.example, replace the misleading N8N_PORT=15678 example with the four non-secret local defaults above, using N8N_WEBHOOK_URL as the .env variable name that feeds WEBHOOK_URL. Do not alter secret placeholders.

- [ ] **Step 4: Run the targeted tests to green**

Run:

    python3 -m pytest \
      tests/test_compose_contract.py::test_resolved_bind_mounts_stay_in_repository_data \
      tests/test_compose_contract.py::test_n8n_is_loopback_only_and_advertises_local_defaults \
      -v

Expected: 2 passed.

- [ ] **Step 5: Review checkpoint**

Run:

    ./ai-stack config
    git diff --check -- compose/base.yml compose/runtime.yml .env.example tests/test_compose_contract.py
    git diff -- compose/base.yml compose/runtime.yml .env.example tests/test_compose_contract.py

Confirm no .env content appears. Do not stage or commit.

---

### Task 3: Packaged and profile-gated media-router

**Files:**
- Create: ai-media-stack/media-router/Dockerfile
- Create: ai-media-stack/media-router/requirements.txt
- Modify: ai-media-stack/media-router/docker-compose.yml
- Modify: compose/runtime.yml
- Modify: tests/test_compose_contract.py

**Interfaces:**
- Consumes: app/router.py exposing app and GET /health; app/classifier.py imported as classifier.
- Produces: image ai-os-media-router, host endpoint http://127.0.0.1:8080/health, Docker aliases on ai-network and ai-media-net, and profile media.

- [ ] **Step 1: Add failing media-router Compose contract tests**

Extend tests/test_compose_contract.py with test_media_router_is_packaged_profiled_and_loopback_only. Assert:

- build.context equals /home/workbench/ai-os/ai-media-stack/media-router;
- profiles equals ["media"];
- no bind mount supplies /app or /app/app;
- the only published port is host_ip 127.0.0.1, published 8080, target 8080;
- network keys are ai-network and ai-media-net.

Add test_media_router_image_imports_router that runs:

    docker build --tag ai-os-media-router-contract-test ai-media-stack/media-router
    docker run --rm --entrypoint python ai-os-media-router-contract-test \
      -c "import router; assert router.health() == {'status': 'ok'}"

The test removes only its temporary stopped test container through --rm. It does not remove images, volumes, or networks.

- [ ] **Step 2: Run the media contract test and verify the expected red state**

Run:

    python3 -m pytest \
      tests/test_compose_contract.py::test_media_router_is_packaged_profiled_and_loopback_only \
      -v

Expected: FAIL because the current service uses python:3.11-slim, a wrong bind mount, no media profile, and a non-loopback port.

Do not run the image-import test until the Dockerfile exists.

- [ ] **Step 3: Add deterministic media-router packaging**

Create ai-media-stack/media-router/requirements.txt:

    fastapi==0.139.0
    uvicorn==0.49.0
    httpx==0.28.1

Create ai-media-stack/media-router/Dockerfile:

    FROM python:3.11-slim
    ENV PYTHONDONTWRITEBYTECODE=1 \
        PYTHONUNBUFFERED=1
    WORKDIR /app
    COPY requirements.txt /app/requirements.txt
    RUN pip install --no-cache-dir -r /app/requirements.txt
    COPY app/router.py app/classifier.py /app/
    EXPOSE 8080
    CMD ["python", "-m", "uvicorn", "router:app", "--host", "0.0.0.0", "--port", "8080"]

Replace the modular media-router definition with a build using:

    build:
      context: ./ai-media-stack/media-router
    container_name: media-router
    restart: "no"
    profiles: ["media"]
    ports:
      - "127.0.0.1:8080:8080"
    healthcheck:
      test: ["CMD", "python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8080/health', timeout=3)"]
      interval: 20s
      timeout: 5s
      retries: 5
      start_period: 10s
    networks:
      - ai-network
      - ai-media-net

Remove the image, working_dir, bind mount, and pip-install command from the modular service.

Update the standalone media-router Compose file to build context ".", use restart "no", publish 127.0.0.1:8080:8080, and rely on the Dockerfile command. Retain the external shared network name ai-media-net.

- [ ] **Step 4: Run media tests to green**

Run:

    python3 -m pytest \
      tests/test_compose_contract.py::test_media_router_is_packaged_profiled_and_loopback_only \
      tests/test_compose_contract.py::test_media_router_image_imports_router \
      -v

Expected: 2 passed, including a real Python import from the built image.

- [ ] **Step 5: Review checkpoint**

Run:

    ./ai-stack config
    git diff --check -- compose/runtime.yml ai-media-stack/media-router tests/test_compose_contract.py
    git diff -- compose/runtime.yml ai-media-stack/media-router tests/test_compose_contract.py

Do not stage or commit.

---

### Task 4: GPU profile exclusivity

**Files:**
- Modify: compose/gpu.yml
- Modify: tests/test_compose_contract.py

**Interfaces:**
- Consumes: the heavy service keys ai-hermes-vllm, ai-code-vllm, ai-vision, and comfyui.
- Produces: no Compose profile capable of selecting more than one heavy service.

- [ ] **Step 1: Add the failing profile exclusivity test**

Extend tests/test_compose_contract.py with test_no_profile_contains_multiple_heavy_services. Build a profile-to-heavy-services mapping from the parsed services object. Use the literal heavy set:

    {"ai-hermes-vllm", "ai-code-vllm", "ai-vision", "comfyui"}

Assert every profile maps to at most one member. Include the full offending mapping in the assertion message.

- [ ] **Step 2: Run the test and verify the expected red state**

Run:

    python3 -m pytest tests/test_compose_contract.py::test_no_profile_contains_multiple_heavy_services -v

Expected: FAIL showing profile gpu contains all four heavy services.

- [ ] **Step 3: Remove only the dangerous aggregate profile**

In compose/gpu.yml:

- change ai-code-vllm profiles from ["coder-gpu", "gpu"] to ["coder-gpu"];
- change ai-hermes-vllm profiles from ["hermes-gpu", "gpu"] to ["hermes-gpu"];
- change ai-vision profiles from ["vision", "gpu"] to ["vision"];
- change comfyui profiles from ["gen", "gpu"] to ["gen"].

Preserve every command, model, memory, healthcheck, port, volume, and the user's existing Hermes tuning.

- [ ] **Step 4: Run Compose contracts to green**

Run:

    python3 -m pytest tests/test_compose_contract.py -v
    ./ai-stack config

Expected: all Compose contract tests pass and canonical config validation exits zero.

- [ ] **Step 5: Review checkpoint**

Run:

    git diff --check -- compose/gpu.yml tests/test_compose_contract.py
    git diff -- compose/gpu.yml tests/test_compose_contract.py

Do not stage or commit.

---

### Task 5: Heavy-only GPU controller lanes

**Files:**
- Create: tests/test_gpu_controller.py
- Modify: orchestrator/gpu_controller.py

**Interfaces:**
- Consumes: Docker container names and readiness URLs from canonical Compose.
- Produces: GPUTrafficController.acquire(target), lease_acquire(lane, holder, ttl), and explicit RuntimeError or ValueError failures.

- [ ] **Step 1: Write failing controller behavior tests**

Create tests/test_gpu_controller.py. Insert /home/workbench/ai-os/orchestrator on sys.path and import GPUTrafficController.

Create RecordingController without calling the production constructor so it does not start a background thread:

    class RecordingController(GPUTrafficController):
        def __init__(self, *, ready=True, start_ok=True):
            self.mode = "exclusive"
            self.active = None
            self._lock = threading.RLock()
            self.events = []
            self.ready = ready
            self.start_ok = start_ok

        def _docker(self, args):
            self.events.append(tuple(args))
            return subprocess.CompletedProcess(
                ["docker", *args],
                0 if self.start_ok or args[0] != "start" else 1,
                stdout="",
                stderr="" if self.start_ok else "container missing",
            )

        def _ping(self, url):
            return False

        def _wait_ready(self, label, url, timeout):
            self.events.append(("wait", label, url, timeout))
            return self.ready

Add table-driven tests for:

- CPU acquisition emits no events and unknown lane raises ValueError;
- HERMES starts ai-hermes-vllm and stops ai-code-vllm, ai-vision, ai-comfyui, hunyuanvideo, and ai-tts-clone;
- CODER starts ai-code-vllm and stops the other heavy services;
- VISION starts ai-vision and stops the other heavy services;
- IMAGEGEN starts ai-comfyui and stops the other heavy services;
- no lane stops or starts ai-ollama or ai-detect;
- a failed target start raises RuntimeError and leaves active as None;
- a readiness timeout raises RuntimeError and leaves active as None;
- lease_acquire accepts HERMES, CODER, VISION, and IMAGEGEN; it rejects CPU
  because no GPU lease is needed and rejects every unknown lane.

Assert controller events, not calls on a mock object. Expected event tuples must be hand-written literals.

- [ ] **Step 2: Run tests and verify the expected failures**

Run:

    python3 -m pytest tests/test_gpu_controller.py -v

Expected: failures because HERMES is not a current lane, CODER starts Ollama, CPU services are stopped, unknown lanes are accepted silently, and Docker/readiness failures do not propagate.

- [ ] **Step 3: Implement explicit heavy lane metadata**

In orchestrator/gpu_controller.py, add class-level dictionaries:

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

Implement _start so a nonzero docker start result raises RuntimeError containing the container name and a matching launcher hint. Keep _stop best-effort because a never-created competitor is an acceptable state.

Implement _switch(lane):

1. read target metadata or raise ValueError;
2. if active equals lane and target responds, return;
3. set active to None;
4. stop every HEAVY_CONTAINERS entry except the target;
5. start the target and raise on failure;
6. wait for readiness and raise RuntimeError on false;
7. set active only after readiness succeeds.

Provide switch_to_hermes, switch_to_coder, switch_to_vision, and switch_to_imagegen as thin calls to _switch.

In acquire, accept CPU as a no-op, dispatch the four heavy lanes, and raise ValueError for unknown targets. Update lease_acquire to use the same dispatch.

Delete the old LLM lane behavior that starts Hermes, Ollama, and detection together. Update the class docstring to state that Ollama and detection are CPU-configured and are never evicted.

- [ ] **Step 4: Run controller tests to green**

Run:

    python3 -m pytest tests/test_gpu_controller.py -v

Expected: all controller tests pass.

- [ ] **Step 5: Review checkpoint**

Run:

    python3 -m py_compile orchestrator/gpu_controller.py
    git diff --check -- orchestrator/gpu_controller.py tests/test_gpu_controller.py
    git diff -- orchestrator/gpu_controller.py tests/test_gpu_controller.py

Do not stage or commit.

---

### Task 6: Model routing and no heavy startup

**Files:**
- Create: orchestrator/model_routing.py
- Create: tests/test_model_routing.py
- Create: tests/test_orchestrator_startup.py
- Modify: orchestrator/main.py
- Modify: orchestrator/tools/imagegen.py
- Modify: litellm.config.yaml

**Interfaces:**
- Consumes: requested public model name.
- Produces: select_model_route(model: str) -> tuple[str, str], with a LiteLLM model and one of CPU, HERMES, CODER, or VISION.

- [ ] **Step 1: Write the failing routing table test**

Create tests/test_model_routing.py with literal cases:

    ("local-llm", ("local-llm", "CPU"))
    ("unknown-client-default", ("local-llm", "CPU"))
    ("local-hermes-ollama", ("local-hermes-ollama", "CPU"))
    ("local-hermes", ("local-hermes", "HERMES"))
    ("local-coder", ("local-coder", "CODER"))
    ("local-vision", ("local-vision", "VISION"))
    ("local-reasoner", ("local-reasoner", "CPU"))
    ("local-agent", ("local-agent", "CPU"))
    ("local-vision-heavy", ("local-vision-heavy", "CPU"))

Import select_model_route from orchestrator/model_routing.py and assert each literal result.

- [ ] **Step 2: Write the failing startup behavior test**

Create tests/test_orchestrator_startup.py. Import orchestrator/main.py with the repository root and orchestrator directory on sys.path.

Use a RecordingGPU whose acquire method appends the requested lane, signals a
threading.Event, and returns contextlib.nullcontext. Replace main.gpu,
main.init_qdrant, main.log_event, and main.bus with controlled fakes, then run:

    asyncio.run(main.startup_event())

Wait up to 0.5 seconds on the RecordingGPU event so the current background
thread has a deterministic opportunity to run, then assert
RecordingGPU.events is empty. This observes startup behavior through the real
startup function and remains valid after the threading import is removed.

- [ ] **Step 3: Run both test files and verify the expected red state**

Run:

    python3 -m pytest tests/test_model_routing.py tests/test_orchestrator_startup.py -v

Expected: model_routing import fails because the module does not exist, and current startup records LLM acquisition.

- [ ] **Step 4: Implement the shared routing policy**

Create orchestrator/model_routing.py:

    def select_model_route(model: str) -> tuple[str, str]:
        value = model.lower()
        if value == "local-hermes-ollama":
            return "local-hermes-ollama", "CPU"
        if "vision-heavy" in value:
            return "local-vision-heavy", "CPU"
        if "vision" in value:
            return "local-vision", "VISION"
        if "coder" in value:
            return "local-coder", "CODER"
        if "reasoner" in value:
            return "local-reasoner", "CPU"
        if "agent" in value or "gpt-oss" in value:
            return "local-agent", "CPU"
        if "hermes" in value:
            return "local-hermes", "HERMES"
        return "local-llm", "CPU"

In orchestrator/main.py:

- import select_model_route;
- remove the startup Thread call, _init_gpu_lane, and now-unused threading import;
- replace chat's model keyword branch with select_model_route(req.model), retaining the attached-image override and respond_as behavior;
- replace _select_litellm_model and its voice caller with select_model_route;
- keep image calls wrapped once in gpu.acquire("IMAGEGEN").

In orchestrator/tools/imagegen.py, remove the GPUTrafficController import, module-level gpu instance, and inner with gpu.acquire("GEN"). Submit and wait directly because callers own the lifecycle lock.

- [ ] **Step 5: Route local-coder to the coder vLLM service**

In litellm.config.yaml, change only local-coder:

    - model_name: local-coder
      litellm_params:
        model: openai/local-coder-vllm
        api_base: http://ai-code-vllm:8000/v1
        api_key: "none"

Preserve all existing Hermes temperature, top_p, token, thinking, and context changes.

- [ ] **Step 6: Run routing, startup, and controller tests to green**

Run:

    python3 -m pytest \
      tests/test_model_routing.py \
      tests/test_orchestrator_startup.py \
      tests/test_gpu_controller.py \
      -v
    python3 -m py_compile \
      orchestrator/model_routing.py \
      orchestrator/main.py \
      orchestrator/tools/imagegen.py

Expected: all tests pass and all three modules compile.

- [ ] **Step 7: Review checkpoint**

Run:

    git diff --check -- \
      orchestrator/model_routing.py orchestrator/main.py \
      orchestrator/tools/imagegen.py litellm.config.yaml \
      tests/test_model_routing.py tests/test_orchestrator_startup.py
    git diff -- \
      orchestrator/model_routing.py orchestrator/main.py \
      orchestrator/tools/imagegen.py litellm.config.yaml \
      tests/test_model_routing.py tests/test_orchestrator_startup.py

Do not stage or commit.

---

### Task 7: Operator documentation

**Files:**
- Modify: README.md
- Modify: docs/GETTING_STARTED.md
- Modify: docs/runbook.md

**Interfaces:**
- Consumes: the final launcher command surface from Task 1.
- Produces: one exact operational workflow with no bare Docker Compose profile commands for canonical services.

- [ ] **Step 1: Update README quick start and service lifecycle**

Replace make up and bare Compose examples with:

    ./ai-stack config
    ./ai-stack core
    ./ai-stack status
    ./ai-stack gpu-status

Add a compact on-demand table for hermes, coder, vision, comfy, voice, media, detect, jobs, and gpu-stop. State that core excludes nginx and every GPU-heavy service. State n8n is http://127.0.0.1:5678 and media-router is http://127.0.0.1:8080 after their respective starts.

- [ ] **Step 2: Rewrite canonical operations in GETTING_STARTED**

Update setup, start, service map, ComfyUI, voice, GPU, and quick-sanity sections so every canonical operation uses ./ai-stack.

Document this sequence:

    ./ai-stack core
    ./ai-stack hermes
    ./ai-stack coder
    ./ai-stack vision
    ./ai-stack comfy
    ./ai-stack gpu-stop

Explain that each heavy start stops competing heavy containers, never removes them, and first use may pull or build an image. Explain that CPU Ollama remains available without occupying the RTX 5090 because CUDA is hidden in Compose.

Keep consent-gated voice-clone instructions clearly separate because compose/voice-clone.yml is outside the canonical six-file project.

- [ ] **Step 3: Add exact troubleshooting to the runbook**

Replace canonical bare Compose diagnosis with launcher commands. Add sections for:

- ./ai-stack config fails;
- resolved bind path points beneath compose/;
- GPU target container has not been created;
- heavy lane readiness timeout or OOM;
- ./ai-stack gpu-stop and ./ai-stack gpu-status;
- n8n internally healthy but localhost:5678 unavailable;
- media-router import failure or missing ai-media-net;
- nginx exclusion from core and the approval required before public routing.

Rollback examples must use compose stop through the launcher compatibility command and must explicitly forbid down -v, prune, or bind-directory deletion.

- [ ] **Step 4: Documentation review checkpoint**

Run:

    rg -n -e 'make up' -e 'docker compose --profile (gpu|gen|vision|coder-gpu|hermes-gpu)' \
      README.md docs/GETTING_STARTED.md docs/runbook.md
    git diff --check -- README.md docs/GETTING_STARTED.md docs/runbook.md
    git diff -- README.md docs/GETTING_STARTED.md docs/runbook.md

Review every remaining match. Keep only examples explicitly marked as legacy or outside the canonical six-file project. Do not stage or commit.

---

### Task 8: Fresh verification and runtime health checks

**Files:**
- Verify all files changed in Tasks 1-7.
- Do not create verification artifacts under data/, secrets/, models/, or hf-cache/.

**Interfaces:**
- Consumes: complete implementation.
- Produces: fresh evidence for syntax, tests, Compose validity, bind preservation, localhost access, media-router health, GPU state, and final diff.

- [ ] **Step 1: Run the full static and automated test suite**

Run:

    bash tests/test_ai_stack.sh
    bash -n ai-stack scripts/ai-stack tests/test_ai_stack.sh
    python3 -m pytest \
      tests/test_compose_contract.py \
      tests/test_gpu_controller.py \
      tests/test_model_routing.py \
      tests/test_orchestrator_startup.py \
      -v
    python3 -m py_compile \
      orchestrator/gpu_controller.py \
      orchestrator/model_routing.py \
      orchestrator/main.py \
      orchestrator/tools/imagegen.py

Expected: all commands exit zero with no test failures.

- [ ] **Step 2: Validate canonical Compose and resolved paths without rendering secrets**

Run:

    ./ai-stack config
    docker compose \
      --project-name ai-os \
      --project-directory /home/workbench/ai-os \
      --env-file /home/workbench/ai-os/.env \
      -f /home/workbench/ai-os/compose/base.yml \
      -f /home/workbench/ai-os/compose/runtime.yml \
      -f /home/workbench/ai-os/compose/memory.yml \
      -f /home/workbench/ai-os/compose/jobs.yml \
      -f /home/workbench/ai-os/compose/voice.yml \
      -f /home/workbench/ai-os/compose/gpu.yml \
      config -q

Use the already-tested no-interpolation JSON helper to report only bind source and target pairs. Do not print environment sections.

- [ ] **Step 3: Build and start only media-router**

Run:

    ./ai-stack compose build media-router
    ./ai-stack media
    curl -fsS http://127.0.0.1:8080/health
    ./ai-stack compose ps -a media-router

Expected: health returns {"status":"ok"} and media-router is the only optional service started by this step. Do not start ComfyUI or Hunyuan.

- [ ] **Step 4: Preserve and verify the n8n data bind during localhost publication**

Before recreation, run:

    docker inspect --format '{{range .Mounts}}{{.Source}} -> {{.Destination}}{{println}}{{end}}' ai-n8n

Confirm the source is /home/workbench/ai-os/data/n8n.

Then run:

    ./ai-stack compose up -d --no-deps n8n
    curl -fsS http://127.0.0.1:5678/healthz
    docker inspect --format '{{range .Mounts}}{{.Source}} -> {{.Destination}}{{println}}{{end}}' ai-n8n

Expected: health succeeds and the same source remains mounted at /home/node/.n8n. Stop if the pre-recreation mount is not exactly the expected repository data path.

- [ ] **Step 5: Run read-only service and GPU health checks**

Run:

    ./ai-stack status
    ./ai-stack gpu-status
    curl -fsS http://127.0.0.1:8001/healthz
    curl -fsS http://127.0.0.1:9001/healthz
    curl -fsS http://127.0.0.1:9002/healthz
    curl -fsS http://127.0.0.1:9003/healthz

Record any pre-existing unhealthy service separately. Do not restart nginx or a GPU-heavy container merely to make status look clean.

- [ ] **Step 6: Inspect final diff and repository state**

Run:

    git diff --check
    git status --short --branch
    git diff -- \
      ai-stack scripts/ai-stack Makefile .env.example \
      compose/base.yml compose/runtime.yml compose/gpu.yml \
      ai-media-stack/media-router \
      orchestrator/gpu_controller.py orchestrator/model_routing.py \
      orchestrator/main.py orchestrator/tools/imagegen.py \
      litellm.config.yaml tests README.md docs/GETTING_STARTED.md docs/runbook.md

Include untracked design and plan files in the final file inventory. Clearly separate the user's pre-existing diffs from changes made by this implementation. Do not stage, commit, or push.

- [ ] **Step 7: Present the final report**

Report:

- exact files created and modified;
- launcher command behavior;
- n8n and media-router diagnosis and outcome;
- GPU lifecycle and profile changes;
- tests and fresh command results with pass/fail counts;
- service health and any remaining issue;
- runtime changes performed, limited to media-router start and n8n recreation;
- rollback commands;
- complete diff availability and confirmation that nothing was staged, committed, pushed, exposed publicly, pruned, deleted, or credential-modified.
