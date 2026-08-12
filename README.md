# ai-os

A local-first, modular AI operating system for a single high-end workstation. Targets a Ryzen 9950X3D + RTX 5090 (Blackwell) under WSL2 + Docker.

## What this is

A self-hosted "Jarvis" — local LLM inference, voice I/O, multimodal generation/detection, persistent memory, and an agent framework — running on your own GPU with no cloud dependency by default.

## Hardware target

- **CPU:** AMD Ryzen 9 9950X3D
- **GPU:** NVIDIA RTX 5090 (Blackwell, sm_120) — requires CUDA 12.8+ and PyTorch 2.6+
- **OS:** Windows 11 host + WSL2 (Ubuntu) for the runtime
- **Storage:** SSD with ≥200 GB free for model weights and caches

## Status

Phases 1–7 of the refactor are shipped. See [ARCHITECTURE.md](ARCHITECTURE.md) for design and the plan at `~/.claude/plans/generic-painting-eclipse.md` for history.

The running stack (Docker Compose):

- **Ollama** — primary LLM serving
- **vLLM (Qwen2.5-VL-7B)** — vision/multimodal
- **LiteLLM** — OpenAI-compat gateway
- **ai-orchestrator** — FastAPI router + GPU traffic controller (port 8001)
- **ai-stt** — faster-whisper speech-to-text (port 8003)
- **ai-tts** — Kokoro text-to-speech (port 8004)
- **ai-tts-clone** — XTTS voice cloning, **consent-gated** profile
- **ai-detect** — Florence-2 detection (port 8006)
- **rag-worker** — ingestion + retrieval
- **Qdrant** — vector memory
- **LibreChat** — chat UI (port 3080)
- **n8n** — low-code workflows
- **ComfyUI** *(profile `gen`, opt-in)* — image and on-demand video generation (Wan 2.1/2.2)
- **ai-job-worker** *(profile `gen`/`jobs`, opt-in)* — async image/video job execution

## Quick start

```bash
cp .env.example .env
# fill in passwords (see docs/GETTING_STARTED.md §2)
make preflight       # verify host
./ai-stack config    # validate the canonical six-file Compose project
./ai-stack core      # start the CPU/core services
./ai-stack status    # show existing project containers, including stopped ones
./ai-stack gpu-status
```

`core` excludes nginx and every GPU-heavy service. Repository configuration
publishes n8n only on http://127.0.0.1:5678 after `core` starts; an older live
container may not show that binding until it is safely recreated in the runtime
application milestone. LibreChat remains at http://localhost:3080 and the API
at http://127.0.0.1:8001.

Start optional services only when you need them:

| Command | Starts or performs |
|---|---|
| `./ai-stack hermes` | Hermes vLLM; stops competing heavy GPU containers first |
| `./ai-stack coder` | Local Qwen2.5-Coder-7B vLLM; stops competing heavy GPU containers first |
| `./ai-stack vision` | Vision vLLM; stops competing heavy GPU containers first |
| `./ai-stack comfy` | ComfyUI interactive/UI access (127.0.0.1:8188); stops competing heavy GPU containers first |
| `./ai-stack video` | On-demand video generation (ComfyUI + job worker, no published port); stops competing heavy GPU containers first |
| `./ai-stack video-models <fast\|quality\|all>` | Download pinned, checksum-verified video models (no GPU) |
| `./ai-stack video-signing-init` | Create the local C2PA signing identity for video (no GPU, no network) |
| `./ai-stack voice` | CPU STT and TTS services |
| `./ai-stack media` | Local media-router at http://127.0.0.1:8080 |
| `./ai-stack detect` | CPU detection/OCR service |
| `./ai-stack jobs` | Background job worker |
| `./ai-stack gpu-stop` | Stop all managed heavy GPU workloads |

The media-router is intentionally health-only: it supports local startup and
packaging checks, while generation stays behind the orchestrator's GPU and
provenance controls.

Full walkthrough — including curl examples for chat, voice, image gen, video gen, detection, RAG, and agents — in **[docs/GETTING_STARTED.md](docs/GETTING_STARTED.md)**.

## Layout

```
.
├── orchestrator/        # FastAPI router + GPU traffic controller (active)
├── rag/                 # RAG ingestion (legacy; being wired in Phase 4)
├── rag-worker/          # core RAG ingest/retrieval worker
├── comfyui-src/         # ComfyUI source mirror
├── ComfyUI-Manager/     # ComfyUI custom-nodes manager
├── librechat/           # LibreChat config
├── compose/             # canonical six-file Compose project
├── ai-stack             # canonical selective-service launcher
├── traefik/             # (Phase 6 — replaces nginx ingress)
├── data/                # runtime state (git-ignored)
├── hf-cache/            # Hugging Face model cache (git-ignored)
├── models/              # local model weights (git-ignored)
├── archive/             # quarantined cruft (Phase 1 batch B)
├── docker-compose.yml   # legacy/separate-fragment compatibility
├── ARCHITECTURE.md      # current vs target architecture
└── AGENTS.md            # working agreement for AI-assisted edits
```

## Capability map

| Capability | State | Notes |
|---|---|---|
| LLM inference | ✅ | Ollama + vLLM via LiteLLM gateway |
| Model routing | ✅ | LiteLLM behind the orchestrator |
| Vision / VQA | ✅ | Qwen2.5-VL-7B + Florence-2 |
| Image generation | ✅ | ComfyUI on cu128, curated SD/SDXL/Flux workflows |
| STT (speech in) | ✅ | faster-whisper large-v3 |
| TTS (speech out) | ✅ | Kokoro-82M; XTTS-v2 voice clone (consent-gated) |
| Detection / OCR / grounding | ✅ | Florence-2 (caption, OD, OCR, ground, regions) |
| RAG | ✅ | rag-worker + Qdrant + bge-m3 embeddings + bge-reranker |
| Episodic memory | ✅ | SQLite + JSONL event log |
| Agent framework | ✅ | pydantic-ai with tool registry + permissions |
| Provenance / consent | ✅ | C2PA-style PNG metadata + HMAC consent tokens |
| Voice loop (STT→LLM→TTS) | ✅ | One-call `/v1/voice/turn` |
| Benchmarks | ✅ | `make bench` — LLM, detect, RAG, hardware |
| Video generation | ◐ | On-demand Wan 2.1 (fast) / Wan 2.2 (quality) via ComfyUI, watermarked + C2PA-signed. Code complete and tested; pending the runtime checkpoint (model download + GPU smoke test). |
| Audio gen | ◐ | Future Phase — Stable Audio Open |
| Windows tray client | ◐ | Future Phase — hotword + mic/speaker bridge |

## Safety & local-first commitments

- No cloud LLM call unless you explicitly set `OPENAI_API_KEY` / `ANTHROPIC_API_KEY`.
- Voice cloning (XTTS) and face manipulation refuse to run unless `CONSENT_VOICE_CLONE` / `CONSENT_FACE_CLONE` env flags are set, and require a per-subject consent token.
- Generated media is watermarked and carries C2PA provenance manifests (Phase 5).
- Secrets live in `.env` (git-ignored) or `secrets/` (sops-encrypted in Phase 6).

## Documentation

- **[docs/GETTING_STARTED.md](docs/GETTING_STARTED.md)** — setup + walkthrough of every capability with curl examples
- [docs/runbook.md](docs/runbook.md) — incident playbooks (GPU stuck, OOM, model load failures…)
- [ARCHITECTURE.md](ARCHITECTURE.md) — current state, target state, and the path between
- [AGENTS.md](AGENTS.md) — working agreement for AI-assisted edits in this repo
