# Selective Service Management Design

**Date:** 2026-07-31

## Goal

Provide one safe, maintainable entry point for operating the modular ai-os
Docker Compose stack. CPU-safe services remain available without occupying the
RTX 5090, while Hermes, coder, vision, and ComfyUI workloads are started only
when explicitly requested and never overlap accidentally.

The change must preserve all existing bind-mounted data, named volumes,
credentials, model caches, and working service configuration. It must not make
nginx or n8n publicly accessible.

## Scope

This design covers the canonical Compose project assembled from exactly these
files:

1. `compose/base.yml`
2. `compose/runtime.yml`
3. `compose/memory.yml`
4. `compose/jobs.yml`
5. `compose/voice.yml`
6. `compose/gpu.yml`

It also covers the top-level launcher, the Makefile compatibility surface,
operator documentation, media-router packaging, and the orchestrator GPU
controller behavior required to keep heavy services on demand.

Optional stacks outside those six files, including assignment, code-intel,
observability, and voice cloning, are not folded into the canonical project in
this change. Known legacy GPU containers such as `hunyuanvideo` and
`ai-tts-clone` remain visible to GPU status and stop operations so they cannot
silently compete with a canonical GPU lane.

## Evidence and Problems Being Addressed

- Running the six `-f compose/...` files without an explicit project directory
  resolves bind mounts beneath `compose/`. That would direct PostgreSQL, n8n,
  model caches, memory, and ComfyUI at the wrong host directories.
- Using `/home/workbench/ai-os` as the project directory correctly resolves
  existing data paths, but exposes the current `../litellm.config.yaml` bind as
  inconsistent.
- The existing `scripts/ai-stack` relies on ambient Compose discovery and does
  not pin the required files, `.env`, project directory, or project name.
- The aggregate `gpu` profile includes coder, Hermes, vision, and ComfyUI. A
  generic profile start can therefore request multiple mutually exclusive GPU
  workloads.
- `ai-orchestrator` starts an LLM GPU lane during application startup. That
  starts Hermes even when only the CPU-safe core was requested.
- The GPU controller treats CPU-configured Ollama and Florence detection as GPU
  residents and stops them during lane changes.
- The controller's CODER lane starts Ollama, while `ai-code-vllm` is the service
  operators expect the coder command to start.
- n8n is healthy inside `ai-n8n`, but it has no host port. nginx is stopped and
  its repository configuration only listens on HTTP while n8n advertises an
  HTTPS URL.
- The modular media-router mounts the empty repository `app/` directory at
  `/app/app`, runs Uvicorn from `/app`, and asks it to import `router`. The
  intended module is actually at `ai-media-stack/media-router/app/router.py`.
- No media-router Dockerfile exists; dependencies are installed from the
  network every time the container starts.

## Canonical Launcher

Create an executable top-level `./ai-stack` as the only documented operational
entry point. It computes its own physical repository directory and invokes
Docker Compose with an argument array equivalent to:

```bash
docker compose \
  --project-name ai-os \
  --project-directory /home/workbench/ai-os \
  --env-file /home/workbench/ai-os/.env \
  -f /home/workbench/ai-os/compose/base.yml \
  -f /home/workbench/ai-os/compose/runtime.yml \
  -f /home/workbench/ai-os/compose/memory.yml \
  -f /home/workbench/ai-os/compose/jobs.yml \
  -f /home/workbench/ai-os/compose/voice.yml \
  -f /home/workbench/ai-os/compose/gpu.yml
```

The launcher fails clearly if `.env`, Docker, or Docker Compose is unavailable.
It does not source `.env`, print resolved Compose configuration, or display
environment values.

`scripts/ai-stack` becomes a compatibility shim that executes the top-level
launcher. The Makefile delegates safe management targets to `./ai-stack`.
Destructive Makefile targets are not invoked or broadened by this work.

## Launcher Commands

The supported command surface is:

| Command | Behavior |
|---|---|
| `./ai-stack config` | Run `docker compose config -q` with the canonical invocation. |
| `./ai-stack status` | Show canonical Compose containers without changing state. |
| `./ai-stack core` | Start an explicit CPU-safe core allowlist. Exclude nginx, media-router, voice, detection, jobs worker, and every GPU-heavy service. |
| `./ai-stack hermes` | Stop competing GPU workloads, start only `ai-hermes-vllm`, and wait for `/v1/models`. |
| `./ai-stack coder` | Stop competing GPU workloads, start only `ai-code-vllm`, and wait for `/v1/models`. |
| `./ai-stack vision` | Stop competing GPU workloads, start only `ai-vision`, and wait for `/v1/models`. |
| `./ai-stack comfy` | Stop competing GPU workloads, start only `comfyui`, and wait for its HTTP endpoint. |
| `./ai-stack voice` | Start only CPU-configured `ai-stt` and `ai-tts`. |
| `./ai-stack media` | Start only the CPU media-router. |
| `./ai-stack detect` | Start only CPU-configured `ai-detect`. |
| `./ai-stack jobs` | Start only `ai-job-worker`; ComfyUI remains independently controlled. |
| `./ai-stack gpu-stop` | Stop canonical and known legacy GPU-heavy containers without removing them. |
| `./ai-stack gpu-status` | Show GPU memory/utilization and the state of known GPU-heavy containers. |
| `./ai-stack help` | Show commands, lifecycle behavior, and examples. |

The core allowlist is:

```text
redis postgres qdrant rag-worker n8n portainer librechat librechat-mongo
ollama ai-litellm ai-orchestrator ai-graph-memory ai-causal-engine ai-nats
```

nginx is intentionally omitted. Its current `80:80` publication and hostname
routes must not be activated as a side effect of starting core.

Every selective start names its service explicitly. GPU starts use `--no-deps`
so a target cannot pull another profiled service into the operation. CPU
multi-service commands similarly name their complete intended set.

## GPU Lifecycle

The mutually exclusive heavy set is:

```text
ai-hermes-vllm ai-code-vllm ai-vision ai-comfyui
```

Known legacy competitors are:

```text
hunyuanvideo ai-tts-clone
```

Before starting one canonical heavy target, the launcher stops the other heavy
containers if they are running. Stops are reversible and never include
container removal, image removal, volume removal, pruning, or cache deletion.

The aggregate `gpu` profile is removed from all heavy services. Narrow profiles
remain for backward compatibility where they cannot activate multiple heavy
services: `coder-gpu`, `hermes-gpu`, `vision`, and `gen`. The shared `vision`
profile may also activate CPU detection, and `gen` may also activate the CPU job
worker, but neither may activate a second GPU-heavy service. The canonical
launcher does not rely on these shared profile effects; it always names the
target service.

The existing idle-reaper remains an optional operational mechanism and is
updated to call the canonical GPU stop path or use the same heavy-container
inventory. This work does not install cron jobs, systemd units, or host-level
software.

## Orchestrator GPU Controller

The controller remains the single in-process lock for request-driven lane
changes, but its behavior is aligned with the Compose configuration.

The orchestrator startup event no longer initializes a heavy LLM lane. Starting
core therefore starts no heavy GPU container.

The controller supports these lanes:

| Lane | Target | Competing heavy services stopped |
|---|---|---|
| `CPU` | none | none |
| `HERMES` | `ai-hermes-vllm` | coder, vision, ComfyUI, known clone workload |
| `CODER` | `ai-code-vllm` | Hermes, vision, ComfyUI, known clone workload |
| `VISION` | `ai-vision` | Hermes, coder, ComfyUI, known clone workload |
| `IMAGEGEN` | `ai-comfyui` | Hermes, coder, vision, known clone workload |

CPU-configured `ai-ollama` and `ai-detect` are not stopped during GPU lane
changes. Their Compose definitions hide CUDA, so they do not compete for VRAM.

Docker start failures and readiness timeouts become explicit errors. The
controller must not mark a lane active when its target did not start or did not
become ready. When a target container has not yet been created, the error tells
the operator to run the matching `./ai-stack` command. The launcher remains the
component that can create a missing container from Compose; the orchestrator
does not gain Compose-file mounts or host command execution.

Model routing is aligned as follows:

- `local-llm`, `local-hermes-ollama`, `local-reasoner`, `local-agent`, and the
  existing Ollama-backed heavy aliases use the `CPU` lane.
- `local-hermes` uses `HERMES`.
- `local-coder` uses `CODER` and LiteLLM routes it to `ai-code-vllm`.
- `local-vision` uses `VISION`.
- image generation uses `IMAGEGEN`.

The redundant controller instance and invalid `GEN` acquisition inside
`orchestrator/tools/imagegen.py` are removed. The orchestrator endpoint owns the
single GPU acquisition around image generation, preserving one lock and one
lane vocabulary.

## n8n Access

Publish n8n only as:

```yaml
ports:
  - "127.0.0.1:5678:5678"
```

Use environment-overridable, local-safe defaults:

```text
N8N_HOST=127.0.0.1
N8N_PROTOCOL=http
N8N_EDITOR_BASE_URL=http://127.0.0.1:5678
WEBHOOK_URL=http://127.0.0.1:5678/
```

The repository `.env` is not edited. Existing credential and encryption
variables are not printed, rotated, or changed. nginx remains stopped and its
configuration remains unchanged. A future authenticated public route requires
a separate approval covering TLS termination and reverse-proxy behavior.

## Media Router

Add a Dockerfile and pinned requirements under
`ai-media-stack/media-router/`. The image copies the existing `app/router.py`
and `app/classifier.py` into `/app`, sets `/app` as its working directory, and
runs:

```text
python -m uvicorn router:app --host 0.0.0.0 --port 8080
```

The modular Compose service builds this image, uses the `media` profile, and
publishes only `127.0.0.1:8080:8080`. It joins `ai-network` for canonical
ComfyUI access and the existing external `ai-media-net` for the parked Hunyuan
service. Starting media does not start either GPU backend.

The standalone `ai-media-stack/media-router/docker-compose.yml` is updated to
use the same Dockerfile and command so it cannot drift back to the broken mount
layout.

## Tests and Verification

Tests are written before production changes and must demonstrate the expected
failure against the current repository.

Launcher regression tests use fake `docker` and `nvidia-smi` executables to
assert exact arguments without changing container state. They verify:

- every command includes the canonical project name, project directory,
  `.env`, and six files;
- core contains the CPU allowlist and excludes nginx and GPU services;
- every GPU command stops competitors and starts exactly one heavy target with
  `--no-deps`;
- media, voice, detection, and jobs remain independent;
- GPU stop never issues `down`, `rm`, prune, or volume operations.

GPU-controller unit tests verify:

- CPU acquisition performs no Docker operation;
- each heavy lane stops only competing heavy targets and starts its own target;
- CPU Ollama and detection remain untouched;
- failed starts and readiness timeouts do not set `active`;
- the startup path performs no heavy-lane initialization;
- routing selects the intended CPU or heavy lane.

Compose assertions verify:

- `./ai-stack config` exits zero;
- resolved PostgreSQL, n8n, cache, memory, workflow, and ComfyUI bind sources
  remain under `/home/workbench/ai-os` and not `/home/workbench/ai-os/compose`;
- no profile can activate more than one canonical heavy service;
- n8n and media-router publish only on loopback.

Non-destructive runtime verification includes:

- build and start only media-router, then check `/health`;
- recreate only n8n with its existing data bind, then check localhost `/healthz`;
- inspect mounts before and after n8n recreation to confirm the same host data
  directory;
- run launcher status and GPU status;
- check health of already-running core endpoints without restarting them;
- show `git diff` and `git status`.

No nginx start, public-route test, database rebuild, volume recreation, data
deletion, Docker prune, staging, commit, or push is part of verification.

## Documentation

Update `README.md`, `docs/GETTING_STARTED.md`, and `docs/runbook.md` with exact
launcher commands. Troubleshooting covers:

- wrong Compose project or resolved bind path;
- GPU target not yet created;
- GPU lane readiness timeout or OOM;
- stopping all heavy GPU workloads;
- n8n healthy internally but unavailable on localhost;
- media-router import or network failure;
- why nginx is excluded from core.

## Rollback

Every repository change is reviewable and reversible with a targeted file
revert. Runtime rollback never removes data:

- stop a newly started optional service with the canonical Compose command;
- restore the prior n8n container definition while retaining
  `/home/workbench/ai-os/data/n8n`;
- stop media-router and restore its prior image/command;
- restore the previous GPU-controller files and restart only the orchestrator;
- restore the previous profile declarations.

Rollback must not use `docker compose down -v`, delete bind directories, prune
Docker, or recreate databases.

## Explicit Non-Goals

- No firewall, DNS, Cloudflare, Windows, nginx public-routing, or TLS changes.
- No publication beyond localhost.
- No credential, consent-token, or `.env` value changes.
- No database replacement, migration, or volume recreation.
- No host-level package, cron, or service installation.
- No Kubernetes or new orchestration service.
- No staging, commit, push, or pull request.
