# ai-os — Getting Started

A complete walkthrough: from a fresh clone to running every capability the stack supports. Pair this with [runbook.md](runbook.md) for failure modes and [../ARCHITECTURE.md](../ARCHITECTURE.md) for the design.

---

## 1. Prerequisites

| Component | Requirement | How to check |
|---|---|---|
| OS | Windows 11 + WSL2 (Ubuntu 22.04) | `wsl --version` |
| GPU | NVIDIA RTX 5090 (Blackwell, sm_120) | `nvidia-smi` |
| Driver | NVIDIA driver ≥ 555.x | `nvidia-smi` first line |
| Docker | Docker Desktop with WSL2 backend + GPU support | `docker info \| grep nvidia` |
| RAM | ≥ 32 GB | `grep MemTotal /proc/meminfo` |
| Disk | ≥ 200 GB free on the volume that holds the repo | `df -h .` |
| Python | 3.10+ (host, for `safety/consent` CLI) | `python3 --version` |

The repo runs **inside WSL2** at `~/ai-os`. Open a WSL terminal (not PowerShell) for everything below unless noted.

---

## 2. One-time setup

### 2a. Configure secrets

```bash
cd ~/ai-os
cp .env.example .env
```

Edit `.env` and fill in the `<set-me…>` placeholders. The minimum required for a working stack:

```bash
# Internal databases — generate strong random values
POSTGRES_PASSWORD=<set-me-strong>
N8N_ENCRYPTION_KEY=<set-me-64-char-random>
N8N_BASIC_AUTH_USER=admin
N8N_BASIC_AUTH_PASSWORD=<set-me-strong>

# LibreChat needs two DIFFERENT 128-hex secrets
LIBRECHAT_JWT_SECRET=<generate with: python3 -c "import secrets; print(secrets.token_hex(64))">
LIBRECHAT_JWT_REFRESH_SECRET=<different value, same generator>
LIBRECHAT_ADMIN_EMAIL=<your-email>

# LiteLLM gateway key for orchestrator → models
LITELLM_MASTER_KEY=sk-aios-<python3 -c "import secrets; print(secrets.token_urlsafe(48))">

# Consent HMAC — required if you'll use voice cloning later. Generate once.
AIOS_CONSENT_HMAC_KEY=<python3 -c "import secrets; print(secrets.token_urlsafe(48))">
```

**Optional but useful**:
- `OPENAI_API_KEY` / `ANTHROPIC_API_KEY` — enables cloud passthrough through LiteLLM (leave blank for fully local).
- `NGC_API_KEY` — only needed if you pull NIM images.

Leave consent flags (`CONSENT_VOICE_CLONE`, `CONSENT_FACE_CLONE`) at `0` until you actively need them.

The handy one-liner to mint all internal secrets at once is `make rotate-secrets` (after `.env` exists with placeholder values).

### 2b. Verify the host

```bash
make preflight
```

Expected output: `11 passed, 1 warnings, 0 failed` (the warning is `nvcc not on host`, which is fine — containers ship CUDA).

If anything **fails**, fix before continuing. Common fixes:
- `nvidia runtime NOT registered` → install `nvidia-container-toolkit`, then `sudo systemctl restart docker` (or restart Docker Desktop on Windows).
- `container GPU passthrough` fails → toggle Docker Desktop → Settings → Resources → WSL Integration → off/on.

### 2c. (First-time only) Pull the LLM models you want

Validate the canonical six-file project, then start its core services. The
launcher always supplies the repository `.env`, project directory, project name,
and all six Compose files:

```bash
./ai-stack config
./ai-stack core
```

The Ollama container will auto-pull models on first use, but you can warm them
after core is running:

```bash
docker exec -it ai-ollama ollama pull llama3.1:8b
docker exec -it ai-ollama ollama pull qwen2.5-coder:7b
```

vLLM, Florence-2, Whisper, and Kokoro pull weights to `hf-cache/` on the
first start of each service. A first `hermes`, `coder`, `vision`, `comfy`,
`voice`, or `detect` start may pull images, build an image, and download model
weights, so it can take several minutes. Subsequent starts reuse the containers,
volumes, data, and model caches.

---

## 3. Start the stack

```bash
./ai-stack config
./ai-stack core
./ai-stack status
./ai-stack gpu-status
```

`core` starts the long-running CPU/infrastructure services. It intentionally
excludes nginx and every GPU-heavy service. CPU Ollama stays available without
occupying the RTX 5090 because CUDA is hidden from that container.

Start exactly one heavy GPU lane on demand:

```bash
./ai-stack hermes     # general Hermes vLLM
./ai-stack coder      # coding vLLM
./ai-stack vision     # multimodal vLLM
./ai-stack comfy      # ComfyUI
./ai-stack gpu-stop   # release managed heavy GPU workloads
```

Each heavy start stops competing heavy containers before starting its selected
target. It does not remove containers, volumes, data, or model caches, and it
does not automatically restore the previously selected service. Choose the next
heavy service explicitly.

Use `./ai-stack status` and `./ai-stack gpu-status` for verification. If a
service is `unhealthy` or `Exited`, jump to the relevant section of
[runbook.md](runbook.md).

---

## 4. Service map — what runs where

Internal docker-network URLs (`ai-*:port`) are how services talk to each other. The host-side URLs are what you use from a browser or `curl`.

| Service | Host URL | Internal URL | Purpose |
|---|---|---|---|
| **LibreChat (UI)** | http://localhost:3080 | n/a | Web chat client |
| **Orchestrator (API)** | http://127.0.0.1:8001 | `ai-orchestrator:8000` | OpenAI-compat router + agent host |
| **LiteLLM gateway** | http://127.0.0.1:4000 | `ai-litellm:4000` | Routes to Ollama / vLLM / cloud |
| **Ollama** | http://127.0.0.1:11434 | `ai-ollama:11434` | Local LLMs |
| **vLLM (Qwen2.5-VL)** | http://127.0.0.1:8002 | `ai-vision:8000` | Vision / VQA |
| **STT (Whisper)** | http://127.0.0.1:8003 | `ai-stt:8000` | Speech → text |
| **TTS (Kokoro)** | http://127.0.0.1:8004 | `ai-tts:8000` | Text → speech |
| **Detect (Florence-2)** | http://127.0.0.1:8006 | `ai-detect:8000` | Caption / OD / OCR / grounding |
| **RAG worker** | n/a | `rag-worker:9001` | Ingest + vector search |
| **Qdrant** | http://127.0.0.1:6333 | `ai-qdrant:6333` | Vector DB |
| **ComfyUI** *(opt-in via `comfy`)* | http://127.0.0.1:8188 | `ai-comfyui:8188` | Interactive/UI access — raw, unwatermarked outputs. Not started by `video`; no host port in that mode. |
| **Job worker** *(opt-in via `video`/`jobs`)* | n/a | `ai-job-worker` | Async image/video generation via `/v1/generate` + `/v1/jobs` |
| **n8n** | http://127.0.0.1:5678 | `n8n:5678` | Local-only low-code workflows after core starts |
| **media-router** *(opt-in)* | http://127.0.0.1:8080 | `media-router:8080` | Local health-only packaging service |

**The golden rule:** clients should talk to the **orchestrator** (`8001`), not to individual services. The orchestrator handles GPU eviction, memory logging, consent gates, and routing. Direct service access is for debugging only.

The repository n8n configuration is localhost-only. If n8n was already running
before that configuration changed, its live container may still need the scoped
Task 8 recreation described in [runbook.md](runbook.md). No public reverse proxy
is started by `core`.

---

## 5. Daily workflows

### 5.1 Chat (the everyday case)

**Via the web UI (recommended):**

1. Open http://localhost:3080
2. Create an account (first user = admin)
3. Pick a model: `local-llm` (general), `local-coder` (code-tuned), `local-vision` (image + text)
4. Type — replies stream back

LibreChat talks to LiteLLM through the orchestrator, so every chat is logged to episodic memory and respects the GPU controller.

**Via API (for scripting):**

```bash
curl -s http://127.0.0.1:8001/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "local-llm",
    "messages": [{"role":"user","content":"What is sm_120?"}]
  }' | jq .
```

The model routing keywords (case-insensitive):
- `vision` in the model name → routed to vLLM-Qwen2.5-VL
- `coder` in the model name → routed to coder model
- anything else → `local-llm`

### 5.2 Voice loop — hear, think, speak

Start the canonical CPU STT/TTS pair, then one HTTP call does STT → LLM →
TTS:

```bash
./ai-stack voice
```

```bash
# Record a short clip with arecord, ffmpeg, or paste an existing wav
curl -s -X POST http://127.0.0.1:8001/v1/voice/turn \
  -F "audio=@question.wav" \
  -F "model=local-llm" \
  -F "voice=af_bella" \
  --output reply.wav

# Get the transcript + reply text from headers
curl -sD - -o reply.wav -X POST http://127.0.0.1:8001/v1/voice/turn \
  -F "audio=@question.wav" \
  | grep -E "X-(Transcript|Reply)-B64:" \
  | sed 's/.*: //' | base64 -d
```

**Voice options:** `af_bella` (default, female), `af_sky`, `am_michael` (male), `bf_emma` (British), `bm_george`. Full list at `curl http://127.0.0.1:8004/v1/voices`.

### 5.3 Voice cloning (consent-gated)

This is **off by default** and is not what `./ai-stack voice` starts.
`compose/voice-clone.yml` is intentionally outside the canonical six-file
project, so the narrowly scoped bare Compose command below is intentional. To
enable it:

```bash
# 1. Set consent flag in .env
echo "CONSENT_VOICE_CLONE=1" >> .env

# 2. Mint a per-subject token for a specific recording
python -m safety.consent mint \
  --subject me-2026-05 \
  --sample reference_voice.wav \
  --expires 2027-05-09 \
  > consent.token

# 3. Bring up only the separate clone service
docker compose -f docker-compose.yml -f compose/voice-clone.yml \
  --profile voice-clone up -d --no-deps ai-tts-clone

# 4. Clone — sample MUST be the same wav the token was minted for
curl -s -X POST http://127.0.0.1:8005/v1/audio/speech-clone \
  -F "text=Hello, this is a test of the cloned voice." \
  -F "consent_token=$(cat consent.token)" \
  -F "voice_sample=@reference_voice.wav" \
  -F "language=en" \
  --output cloned.wav
```

The service refuses any request whose sample doesn't match the hash inside the token. Tokens expire. Rotating `AIOS_CONSENT_HMAC_KEY` invalidates all tokens.

### 5.4 Image generation

Start ComfyUI on demand. This stops the competing Hermes, coder, and vision
heavy containers first:

```bash
./ai-stack comfy
```

A subsequent warm start may take about 30 seconds. The first start can take
several minutes while images and weights are prepared; the launcher waits up to
10 minutes for ComfyUI readiness. Once it reports ready:

```bash
# Generate via orchestrator (recommended — logs provenance + handles GPU eviction)
curl -s http://127.0.0.1:8001/v1/images/generations \
  -H "Content-Type: application/json" \
  -d '{
    "prompt": "a cyberpunk samurai under neon rain",
    "workflow": "sdxl_txt2img.json",
    "seed": 42
  }' | jq .
```

For a simpler caller, `/v1/generate` can infer an explicit image or video
command from a bare prompt:

```bash
curl -s http://127.0.0.1:8001/v1/generate \
  -H "Content-Type: application/json" \
  -d '{"prompt":"draw me a small robot"}' | jq .
```

Explicit `type` values (`chat`, `image`, or `video`) remain supported and take
precedence. Inference is deliberately conservative: ambiguous prompts default
to chat, and inferred chat uses the CPU-backed `local-llm`, so intent detection
does not wake an unrelated heavy GPU service. Image and video requests continue
through the existing job queue and GPU coordination paths.

Response:
```json
{
  "prompt_id": "abc-123",
  "workflow": "sdxl_txt2img.json",
  "seed": 42,
  "files": ["ComfyUI_00001_.png"],
  "host_paths": ["data/comfyui/ComfyUI/output/ComfyUI_00001_.png"],
  "view_urls": ["http://127.0.0.1:8001/v1/images/view?filename=ComfyUI_00001_.png&..."]
}
```

Available workflows:
```bash
curl -s http://127.0.0.1:8001/v1/images/workflows | jq .
# {"workflows":["sd15_txt2img.json","sdxl_txt2img.json","flux_dev_txt2img.json"]}
```

Each generated PNG carries embedded provenance metadata (model, prompt, seed, hash) in PNG text chunks, and every generation is logged to `data/memory/events.jsonl`.

The controller serializes heavy-lane requests, but it does not automatically
restore a previously evicted service. Use `./ai-stack hermes`, `coder`,
`vision`, or `comfy` to select the next heavy workload explicitly, and use
`./ai-stack gpu-stop` when finished.

### 5.5 Video generation (on-demand text-to-video)

One-time setup — create the local C2PA signing identity and download the
`fast` preset's model files (~9.8 GB; `quality` adds another ~11.4 GB, `all`
downloads both presets' deduplicated union, ~21.24 GB total). No GPU is used
for either step:

```bash
./ai-stack video-signing-init
./ai-stack video-models fast
```

Check the installed prerequisites without starting Docker, accessing the GPU or
network, or changing files:

```bash
./ai-stack video-status
```

Use `video-status` for model/signing prerequisite state, `status` for Compose
service state, and `gpu-status` for managed GPU and legacy-container state.

Start the generation workload. Like `comfy`, this stops the competing
Hermes/coder/vision containers first, but — unlike `comfy` — it never starts
the localhost-only interactive ComfyUI proxy, so ComfyUI has no published
port in this mode:

```bash
./ai-stack video
```

Submit a fast job:

```bash
curl -s http://127.0.0.1:8001/v1/generate \
  -H "Content-Type: application/json" \
  -d '{"type":"video","prompt":"waves crashing on a rocky shore at dawn","preset":"fast"}' \
  | jq .
# {"job_id": "…", "status": "queued", ...}
```

Poll status, then download the finished clip once `status` is `done`:

```bash
curl -s http://127.0.0.1:8001/v1/jobs/<job-id> | jq .
curl -s http://127.0.0.1:8001/v1/jobs/<job-id>/video -o clip.mp4
```

Cancel a queued or running job:

```bash
curl -s -X POST http://127.0.0.1:8001/v1/jobs/<job-id>/cancel | jq .
```

`quality` uses the same endpoints with `"preset":"quality"`. Presets are
fixed — dimensions, frame count, FPS, and model are pinned per preset, not
caller-controlled:

| Preset | Model | Size | Frames | FPS | Duration |
|---|---|---:|---:|---:|---:|
| `fast` | Wan 2.1 T2V 1.3B | 832×480 | 81 | 16 | ~5.06s |
| `quality` | Wan 2.2 TI2V 5B | 1280×704 | 81 | 24 | ~3.38s |

A successful result's `provenance` block always shows `embedded: true` and
`verified: true` — every published clip is visibly watermarked
(`AI-generated | ai-os`) and C2PA-signed with a **local, self-signed**
identity before it's ever served. That signature verifies correctly with
`c2patool` locally; public C2PA validators will show it as untrusted, since
it isn't backed by a public certificate authority. Any watermark, signing,
or verification failure fails the job — there is no path to a successful
result with an unverified file. Model files are checked by exact byte size
and SHA-256 on every provision run; an existing file that doesn't match is
never overwritten or deleted automatically (fix or remove it, then re-run
`video-models`).

ComfyUI stops itself automatically 120 seconds after the last generation job
finishes (`GPU_GEN_IDLE_STOP_SEC` in `.env`, `0` disables it). Like image
generation, there is no automatic restore of a previously evicted workload —
run `./ai-stack hermes`, `coder`, `vision`, or `video` explicitly for the
next one. `./ai-stack gpu-status` and `./ai-stack gpu-stop` work the same as
for image generation.

See [runbook.md](runbook.md#video-generation) for missing-model,
checksum-mismatch, signing-identity, ComfyUI node-compatibility,
cancellation, timeout, VRAM, and output-path troubleshooting.

### 5.6 Content pipeline (topic + sources -> assembled video)

First-slice proof of concept: manual topic input only (no automated
discovery), tech/AI news niche, Kokoro narration, no music, no upload —
see `docs/superpowers/specs/2026-08-04-content-pipeline-first-slice-design.md`
for the full design and what's deliberately out of scope.

Requires `./ai-stack core` (orchestrator, LiteLLM) plus `./ai-stack video`
(ComfyUI + job worker, for scene visuals) and `./ai-stack voice` (Kokoro
TTS + Whisper STT, for narration and subtitles) all running.

```bash
scripts/run-content-pipeline \
  --topic "Pi-hole 6 Released" \
  --source "https://example.com/pihole-6-release-notes" \
  --source "pasted notes about what changed"
```

This defaults to the persisted `fast` quality profile. To create a run with
the opt-in `polished` contract, select it explicitly:

```bash
scripts/run-content-pipeline \
  --topic "Pi-hole 6 Released" \
  --source "https://example.com/pihole-6-release-notes" \
  --quality-profile polished
```

`polished` records its higher-quality contract now, but its required runtime
backends are not ready until later milestones. Resume commands use the profile
stored on the run; an explicit `--quality-profile` must match that stored
profile.

For a bounded local smoke run, limit the newly generated storyboard before its
scenes are persisted:

```bash
scripts/run-content-pipeline \
  --topic "Why explicit GPU scheduling matters for local AI" \
  --source "Local AI services share one GPU. Explicit scheduling prevents VRAM contention and stops idle heavy workloads." \
  --max-scenes 3
```

`--max-scenes` applies before storyboard persistence. Do not supply it when
resuming a run that already has persisted scenes.

Prints a `run <id>` line, then each stage as it completes. A long-form
video generates ~15-30 scenes, each needing a real GPU generation job —
expect several hours for a full run (see the design spec's GPU-time
discussion). If it's interrupted or fails partway, resume with:

```bash
scripts/run-content-pipeline --resume <run-id>
```

Output lands at `data/content/output/<run-id>.mp4`; pipeline state is
inspectable directly in `data/content/pipeline.sqlite`.

Pipeline work directories remain under `data/content/work/<run-id>/`, and
final videos remain under `data/content/output/`. They stay local and are
never automatically archived or deleted. Export and retention require a later
provenance-complete workflow.

### 5.7 Media-router health (local-only)

The media-router is intentionally health-only. Start it for local packaging and
health checks; it exposes no generation or job API. Real generation stays behind
the orchestrator so GPU scheduling and provenance remain enforced.

```bash
./ai-stack media
curl -fsS http://127.0.0.1:8080/health
```

See [runbook.md](runbook.md#media-router-import-failure-or-missing-network)
if the module import or external Docker network fails.

### 5.8 Detection / VQA (Florence-2)

Multi-task image understanding via one endpoint:

```bash
./ai-stack detect

curl -s http://127.0.0.1:8001/v1/detect \
  -F "image=@photo.jpg" \
  -F "task=caption"            # → "a cat sitting on a windowsill"

curl -s http://127.0.0.1:8001/v1/detect \
  -F "image=@photo.jpg" \
  -F "task=od"                  # → bboxes + labels for every object

curl -s http://127.0.0.1:8001/v1/detect \
  -F "image=@scan.png" \
  -F "task=ocr"                 # → extracted text

curl -s http://127.0.0.1:8001/v1/detect \
  -F "image=@photo.jpg" \
  -F "task=ground" \
  -F "text_input=red car"       # → bbox where "red car" actually is
```

All task names: `caption`, `detailed_caption`, `more_detailed_caption`, `od`, `detect`, `ocr`, `ocr_with_region`, `ground`, `phrase_grounding`, `region_proposal`, `dense_caption`.

### 5.9 RAG — ingest documents, ask questions

**Ingest** (chunks → embeds → stores in Qdrant):

```bash
curl -s -X POST http://127.0.0.1:8001/v1/rag/ingest \
  -F "file=@my_document.pdf"
```

Supported formats: PDF, TXT, MD, CSV, JSON, HTML.

**Query**:

```bash
curl -s -X POST http://127.0.0.1:8001/v1/rag/query \
  -H "Content-Type: application/json" \
  -d '{"query":"what does the doc say about X?","limit":5}' | jq .
```

**Stats**:

```bash
curl -s http://127.0.0.1:8001/v1/rag/stats | jq .
```

### 5.10 Agents (pydantic-ai)

List registered agents:

```bash
curl -s http://127.0.0.1:8001/v1/agents | jq .
```

Run one:

```bash
curl -s -X POST http://127.0.0.1:8001/v1/agents/<name>/run \
  -H "Content-Type: application/json" \
  -d '{"input":"summarize my docs about X"}'
```

To **add a new agent**, use the scaffolding skill:
```
/aios-add-agent <name>
```
That creates `orchestrator/agents/<name>.py` with a working pydantic-ai template; register it in `orchestrator/agents/__init__.py`.

### 5.11 Episodic memory recall

Every chat, agent run, voice turn, and image gen is logged. Recall recent turns:

```bash
# Last 50 turns of any kind
curl -s "http://127.0.0.1:8001/v1/memory/turns?limit=50" | jq .

# Only chat
curl -s "http://127.0.0.1:8001/v1/memory/turns?kind=chat&limit=20" | jq .

# Last 100 orchestrator events (startups, eviction, etc.)
curl -s "http://127.0.0.1:8001/v1/memory/events?limit=100" | jq .
```

Stored at `data/memory/episodic.sqlite` and `data/memory/events.jsonl` — both persist across container restarts.

---

## 6. Day-to-day operations

### Canonical launcher cheat sheet

| Command | What it does |
|---|---|
| `./ai-stack config` | Validate the canonical six-file configuration |
| `./ai-stack core` | Start core services, excluding nginx and heavy GPU services |
| `./ai-stack status` | Show existing project containers, including stopped ones |
| `./ai-stack hermes` | Select the Hermes heavy GPU workload |
| `./ai-stack coder` | Select local Qwen2.5-Coder-7B through vLLM (8K context) |
| `./ai-stack vision` | Select the vision heavy GPU workload |
| `./ai-stack comfy` | Select ComfyUI for interactive/UI access (publishes 127.0.0.1:8188) |
| `./ai-stack video` | Select on-demand video generation (ComfyUI + job worker, no published port, no interactive proxy) |
| `./ai-stack video-models <fast\|quality\|all>` | Download pinned, checksum-verified video models. No GPU, no Compose. |
| `./ai-stack video-status` | Read-only check of fast video-model and C2PA signing prerequisites. No GPU, network, Compose, or filesystem changes. |
| `./ai-stack video-signing-init` | Create the local C2PA signing identity for video. No GPU, no network, no Compose. |
| `./ai-stack voice` | Start CPU STT and TTS |
| `./ai-stack media` | Start the local media-router for health/troubleshooting |
| `./ai-stack detect` | Start CPU Florence-2 detection |
| `./ai-stack jobs` | Start the background job worker |
| `./ai-stack gpu-stop` | Stop managed and known legacy heavy GPU containers |
| `./ai-stack gpu-status` | Show heavy container state and `nvidia-smi` |
| `./ai-stack compose logs -f ai-orchestrator` | Tail one canonical service |
| `./ai-stack compose stop <service>` | Stop named canonical services without deleting data |

The Makefile still provides repository maintenance commands that are not
Compose lifecycle shortcuts:

| Command | What it does |
|---|---|
| `make bench` | Run latency benchmarks (pytest) |
| `make preflight` | Re-run host checks |
| `make rotate-secrets` | Regenerate internal secrets in `.env` (intentional credential rotation only) |
| `make archive-cruft DRY_RUN=0` | Move stale files to `archive/` |

### When you stop using the machine

```bash
./ai-stack gpu-stop
./ai-stack compose stop ai-stt ai-tts media-router ai-detect ai-job-worker
./ai-stack compose stop   # stop core/default services
```

These stop commands keep containers, volumes, data, and caches.

To free GPU memory without stopping everything:

```bash
./ai-stack gpu-stop
```

Never use `down -v`, Docker prune, or delete bind-mounted directories as a
routine stop or troubleshooting step.

### Updating models

**Ollama:**
```bash
docker exec -it ai-ollama ollama pull <model>:<tag>
```

**HuggingFace-pulled models (vLLM, Florence-2, Whisper, Kokoro):**
Change the model env var in `.env` (e.g., `FLORENCE_MODEL=microsoft/Florence-2-large`), then:
```bash
./ai-stack compose up -d --no-deps --force-recreate <service>
```
First boot pulls the new weights.

### Adding a new LLM to the gateway

```
/aios-add-model <model-id>
```
The skill edits `litellm.config.yaml` and warms the cache.

---

## 7. Efficient workflow patterns

These are the **load patterns** that match the GPU controller's design:

### Pattern A — Chat-heavy, occasional gen

- Keep `./ai-stack core` services up.
- Use CPU Ollama through LibreChat for routine chat without reserving VRAM.
- Run `./ai-stack hermes` for a heavy general-model session.
- Run `./ai-stack comfy` when you switch to image generation, then select the
  next heavy service explicitly or run `./ai-stack gpu-stop`.

### Pattern B — Batch image gen

- Start ComfyUI explicitly: `./ai-stack comfy`.
- Use `/v1/images/generations` in a loop. The controller holds ComfyUI's lane.
- When done: `./ai-stack gpu-stop` to free VRAM.

### Pattern C — Voice assistant

- Start the CPU voice pair with `./ai-stack voice`.
- Add a hotkey or hotword client (Phase 3 step 4, future Windows tray) → mic → `/v1/voice/turn` → speaker.
- Each turn is ~1–2 s end-to-end on the 5090 (STT ~200 ms, LLM ~500 ms, TTS ~300 ms).
- Voice cloning is per-recording — mint one token per voice you legitimately have rights to clone.

### Pattern D — RAG-augmented Q&A

1. Ingest your corpus once: loop `/v1/rag/ingest` over a folder.
2. Build a small agent that calls `/v1/rag/query` before generating, then concatenates the top chunks into the prompt.
3. Scaffold the agent with `/aios-add-agent`.

### Pattern E — Long-running session memory

- Episodic memory is **on by default** (`MEMORY_LOG_CONTENT=1`).
- Query recent turns at the start of an agent run to give it context: `/v1/memory/turns?kind=agent&limit=10`.
- Set `MEMORY_LOG_CONTENT=0` if you want timestamps/metadata only (PII-light mode).

---

## 8. Where to look when things break

| Symptom | First action |
|---|---|
| Service `unhealthy` | `./ai-stack status`, then `./ai-stack compose logs --tail=100 <service>` |
| GPU pinned at 100% with no requests | `./ai-stack gpu-status`, then `./ai-stack gpu-stop` |
| Chat returns "Model request timed out" | `./ai-stack compose logs --tail=50 ollama` |
| Image gen 504 | Start/select ComfyUI with `./ai-stack comfy` |
| Video job stuck `queued`/504 | `./ai-stack video` (worker/ComfyUI not started); see [runbook.md](runbook.md#video-generation) |
| Video job `error` (model/checksum/signing/verification) | See [runbook.md](runbook.md#video-generation) |
| Detect returns 503 | Run `./ai-stack detect`; first model load may take several minutes |
| Voice endpoint unavailable | Start the canonical CPU pair with `./ai-stack voice` |
| n8n healthy internally but unavailable locally | Verify the live binding as described in [runbook.md](runbook.md#n8n-is-healthy-internally-but-unavailable-on-localhost) |
| media-router import or network error | See [media-router troubleshooting](runbook.md#media-router-import-failure-or-missing-network) |
| Voice clone refuses to start | See [runbook.md](runbook.md#voice-clone-refuses-to-start) |
| Anything weirder | [docs/runbook.md](runbook.md) has playbooks for the common failures |

---

## 9. Where to add new things

Read [AGENTS.md](../AGENTS.md) for the conventions. The short version:

| You want to add… | Goes under… |
|---|---|
| New agent | `orchestrator/agents/<name>.py` (`/aios-add-agent <name>`) |
| New tool (file fetch, API call, etc.) | `orchestrator/tools/<name>.py` + register in `tools/__init__.py` |
| New model | `litellm.config.yaml` (`/aios-add-model <id>`) |
| New microservice (audio gen, etc.) | `services/<name>/` + a compose snippet under `compose/` |
| New ComfyUI workflow | `comfyui/workflows/<name>.json` |
| New benchmark | `bench/test_<thing>.py` |
| New safety probe | `safety/redteam/` |

---

## 10. Quick sanity sequence (after first `./ai-stack core`)

Run this once to confirm everything from the orchestrator's perspective:

```bash
# Canonical config and service state
./ai-stack config
./ai-stack status
./ai-stack gpu-status

# CPU chat through core Ollama
curl -s http://127.0.0.1:8001/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"local-llm","messages":[{"role":"user","content":"reply with just OK"}]}' \
  | jq '.choices[0].message.content'

# Detect (on demand; create a test image first)
./ai-stack detect
python3 -c "from PIL import Image; Image.new('RGB',(256,256),color='red').save('/tmp/t.jpg')"
curl -s -F "image=@/tmp/t.jpg" -F "task=caption" http://127.0.0.1:8001/v1/detect | jq '.result'

# RAG stats
curl -s http://127.0.0.1:8001/v1/rag/stats | jq .

# Memory
curl -s "http://127.0.0.1:8001/v1/memory/events?limit=5" | jq .
```

The launcher commands must exit successfully, and each API response should be
valid for its endpoint. Stop any selected heavy workload with
`./ai-stack gpu-stop` when the check is complete.
