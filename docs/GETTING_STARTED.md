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

The Ollama container will auto-pull models on first use, but you can warm them now:

```bash
docker compose up -d ollama
docker exec -it ai-ollama ollama pull llama3.1:8b
docker exec -it ai-ollama ollama pull qwen2.5-coder:7b
```

vLLM, Florence-2, Whisper, and Kokoro pull weights to `hf-cache/` on first start of each service. First boot of those is slow (~minutes per model). Subsequent restarts are fast.

---

## 3. Start the stack

```bash
make up
```

This is `docker compose up -d` — it brings up every service except the `gen` and `voice-clone` profiles (those are opt-in for safety/cost reasons).

Verify everything came up healthy:

```bash
make status   # services + GPU + endpoints summary
make health   # actually hits each /healthz endpoint
```

A healthy stack shows:
- All services `Up` (some `(healthy)`, others just `Up` because they don't define healthchecks).
- GPU has ~4 GB used at idle (Ollama keeps the default model warm).
- Every endpoint in `make health` reports `OK`.

If something is `unhealthy` or `Exited`, jump to the relevant section of [runbook.md](runbook.md).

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
| **RAG worker** | n/a | `ai-rag-worker:9001` | Ingest + vector search |
| **Qdrant** | http://127.0.0.1:6333 | `ai-qdrant:6333` | Vector DB |
| **ComfyUI** *(opt-in)* | http://127.0.0.1:8188 | `ai-comfyui:8188` | Image generation |
| **n8n** | http://localhost:15678 | n/a | Low-code workflows |
| **Traefik dash** | http://localhost:8081 | n/a | Reverse proxy admin |

**The golden rule:** clients should talk to the **orchestrator** (`8001`), not to individual services. The orchestrator handles GPU eviction, memory logging, consent gates, and routing. Direct service access is for debugging only.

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

One HTTP call does STT → LLM → TTS:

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

This is **off by default**. To enable:

```bash
# 1. Set consent flag in .env
echo "CONSENT_VOICE_CLONE=1" >> .env

# 2. Mint a per-subject token for a specific recording
python -m safety.consent mint \
  --subject me-2026-05 \
  --sample reference_voice.wav \
  --expires 2027-05-09 \
  > consent.token

# 3. Bring up the clone profile
docker compose --profile voice-clone up -d ai-tts-clone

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

ComfyUI is in the `gen` profile. Start it on demand:

```bash
docker compose --profile gen up -d ai-comfyui
```

Wait ~30 seconds for it to load, then:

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

Response:
```json
{
  "prompt_id": "abc-123",
  "workflow": "sdxl_txt2img.json",
  "seed": 42,
  "files": ["ComfyUI_00001_.png"],
  "host_paths": ["data/comfyui/ComfyUI/output/ComfyUI_00001_.png"],
  "view_urls": ["http://127.0.0.1:8188/view?filename=ComfyUI_00001_.png&..."]
}
```

Available workflows:
```bash
curl -s http://127.0.0.1:8001/v1/images/workflows | jq .
# {"workflows":["sd15_txt2img.json","sdxl_txt2img.json","flux_dev_txt2img.json"]}
```

Each generated PNG carries embedded provenance metadata (model, prompt, seed, hash) in PNG text chunks, and every generation is logged to `data/memory/events.jsonl`.

**The GPU controller automatically evicts ComfyUI when an LLM/vision request comes in, and restores it on the next image request.** No manual coordination needed.

### 5.5 Detection / VQA (Florence-2)

Multi-task image understanding via one endpoint:

```bash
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

### 5.6 RAG — ingest documents, ask questions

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

### 5.7 Agents (pydantic-ai)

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

### 5.8 Episodic memory recall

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

### Makefile cheat sheet

| Command | What it does |
|---|---|
| `make up` | Start the stack |
| `make down` | Stop the stack (keeps volumes) |
| `make ps` | Show running services |
| `make logs SERVICE=ai-orchestrator` | Tail one service's logs |
| `make logs` | Tail everything (very chatty) |
| `make status` | Services + GPU + endpoint summary |
| `make health` | Hit each `/healthz` and report |
| `make restart` | Restart all services |
| `make bench` | Run latency benchmarks (pytest) |
| `make preflight` | Re-run host checks |
| `make rotate-secrets` | Regenerate internal secrets in `.env` |
| `make archive-cruft DRY_RUN=0` | Move stale files to `archive/` |
| `make clean` | **Destructive** — removes containers + volumes |

### When you stop using the machine

```bash
make down   # keeps your data and caches
```

To free GPU memory without stopping everything:

```bash
docker compose stop ai-comfyui ai-vision
```

### Updating models

**Ollama:**
```bash
docker exec -it ai-ollama ollama pull <model>:<tag>
```

**HuggingFace-pulled models (vLLM, Florence-2, Whisper, Kokoro):**
Change the model env var in `.env` (e.g., `FLORENCE_MODEL=microsoft/Florence-2-large`), then:
```bash
docker compose up -d --force-recreate <service>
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

- Keep the stack up 24/7.
- Use LibreChat for chat.
- Generate images ad-hoc; ComfyUI gets evicted by the controller when you switch back to chat.
- **No manual action needed** — this is the default behavior.

### Pattern B — Batch image gen

- Start ComfyUI explicitly: `docker compose --profile gen up -d ai-comfyui`.
- Use `/v1/images/generations` in a loop. The controller holds ComfyUI's lane.
- When done: `docker compose stop ai-comfyui` to free VRAM.

### Pattern C — Voice assistant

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
| Service `unhealthy` | `make logs SERVICE=<name>` |
| GPU pinned at 100% with no requests | `make status`, then `docker compose restart` the hog |
| Chat returns "Model request timed out" | `docker logs ai-ollama \| tail -50` |
| Image gen 504 | ComfyUI not started: `docker compose --profile gen up -d ai-comfyui` |
| Detect returns 503 | Florence-2 still loading; wait 60–90s and retry |
| Voice clone refuses to start | See [runbook.md](runbook.md#voice-clone-refuses-to-start) |
| Anything weirder | [docs/runbook.md](runbook.md) has playbooks for the common failures |

---

## 9. Where to add new things

Read [CLAUDE.md](../CLAUDE.md) for the conventions. The short version:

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

## 10. Quick sanity sequence (after first `make up`)

Run this once to confirm everything from the orchestrator's perspective:

```bash
# Health
make health

# Chat
curl -s http://127.0.0.1:8001/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"local-llm","messages":[{"role":"user","content":"reply with just OK"}]}' \
  | jq '.choices[0].message.content'

# Detect (create a test image first)
python3 -c "from PIL import Image; Image.new('RGB',(256,256),color='red').save('/tmp/t.jpg')"
curl -s -F "image=@/tmp/t.jpg" -F "task=caption" http://127.0.0.1:8001/v1/detect | jq '.result'

# RAG stats
curl -s http://127.0.0.1:8001/v1/rag/stats | jq .

# Memory
curl -s "http://127.0.0.1:8001/v1/memory/events?limit=5" | jq .
```

All four should return reasonable output. If yes — you're set.
