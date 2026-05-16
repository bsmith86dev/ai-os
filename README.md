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
- **ComfyUI** *(profile `gen`, opt-in)* — image generation

## Quick start

```bash
cp .env.example .env
# fill in passwords (see docs/GETTING_STARTED.md §2)
make preflight   # verify host
make up          # start the stack
make health      # confirm every service is OK
```

UI: http://localhost:3080 · API: http://127.0.0.1:8001

Full walkthrough — including curl examples for chat, voice, image gen, detection, RAG, and agents — in **[docs/GETTING_STARTED.md](docs/GETTING_STARTED.md)**.

## Layout

```
.
├── orchestrator/        # FastAPI router + GPU traffic controller (active)
├── rag/                 # RAG ingestion (legacy; being wired in Phase 4)
├── rag-worker/          # ingest worker (not yet in compose)
├── comfyui-src/         # ComfyUI source mirror
├── ComfyUI-Manager/     # ComfyUI custom-nodes manager
├── librechat/           # LibreChat config
├── traefik/             # (Phase 6 — replaces nginx ingress)
├── data/                # runtime state (git-ignored)
├── hf-cache/            # Hugging Face model cache (git-ignored)
├── models/              # local model weights (git-ignored)
├── archive/             # quarantined cruft (Phase 1 batch B)
├── docker-compose.yml   # active stack
├── ARCHITECTURE.md      # current vs target architecture
└── CLAUDE.md            # working agreement for AI-assisted edits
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
| Audio / video gen | ◐ | Future Phase — Stable Audio Open + AnimateDiff |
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
- [CLAUDE.md](CLAUDE.md) — conventions for AI-assisted edits in this repo
