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

In transition. Discovery is complete; we are mid-Phase-1 of the refactor described in [ARCHITECTURE.md](ARCHITECTURE.md). The full plan lives at `~/.claude/plans/generic-painting-eclipse.md`.

The currently-running stack (Docker Compose):

- **Ollama** — primary LLM serving (port 11434)
- **vLLM (Qwen2.5-VL-7B)** — vision/multimodal (port 8002)
- **ai-orchestrator** — FastAPI router + GPU traffic controller (port 8001)
- **Qdrant** — vector memory (port 6333)
- **LibreChat** — chat UI (port 3080)
- **n8n** — low-code workflows
- **Postgres / Redis / MongoDB** — backing stores
- **ComfyUI** *(profile `gen`, not auto-started)* — image generation

## Quick start (current state, pre-refactor)

```bash
cp .env.example .env
# fill in passwords and (optional) external API keys
docker compose up -d
# UI: http://localhost:3080  (LibreChat)
# API: http://localhost:8001 (orchestrator)
```

After Phase 2 ships, the canonical entrypoint will be a `Makefile` (`make up`, `make down`, `make bench`).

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
| LLM inference | ✅ | Ollama; vLLM for advanced |
| Model routing | ◐ | Orchestrator routes; LiteLLM gateway pending (Phase 2) |
| Vision / VQA | ✅ | Qwen2.5-VL-7B |
| Image generation | ◐ | ComfyUI present; needs cu128 rebuild for RTX 5090 |
| STT (speech in) | ✗ | Phase 3 — faster-whisper |
| TTS (speech out) | ✗ | Phase 3 — Kokoro + (consent-gated) XTTS |
| RAG / memory | ◐ | Qdrant up; ingestion worker not wired |
| Agent framework | ✗ | Phase 4 — pydantic-ai |
| Coding assistance | ✗ | Use Claude Code or future Continue.dev wiring |
| Audio / video gen | ✗ | Phase 5 — Stable Audio Open + AnimateDiff |

## Safety & local-first commitments

- No cloud LLM call unless you explicitly set `OPENAI_API_KEY` / `ANTHROPIC_API_KEY`.
- Voice cloning (XTTS) and face manipulation refuse to run unless `CONSENT_VOICE_CLONE` / `CONSENT_FACE_CLONE` env flags are set, and require a per-subject consent token.
- Generated media is watermarked and carries C2PA provenance manifests (Phase 5).
- Secrets live in `.env` (git-ignored) or `secrets/` (sops-encrypted in Phase 6).

## Documentation

- [ARCHITECTURE.md](ARCHITECTURE.md) — current state, target state, and the path between
- [CLAUDE.md](CLAUDE.md) — conventions for AI-assisted edits in this repo
