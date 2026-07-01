# ai-os Architecture

## Overview

A local-first AI OS layered as: **edge clients** → **gateway / API** → **agent runtime** → **model services** → **state stores**. All heavy compute is on a single RTX 5090 GPU under WSL2; a Windows-side companion handles audio I/O and global hotword.

## Current state (snapshot)

```
                     ┌──────────────────────┐
   Browser ──────────┤  LibreChat (3080)    │
                     └──────────┬───────────┘
                                │
                     ┌──────────▼─────────────────────┐
                     │  ai-orchestrator (8001)        │
                     │  • FastAPI router              │
                     │  • GPUTrafficController        │
                     │     evicts ai-comfyui          │
                     └─┬────────────┬───────────┬─────┘
                       │            │           │
              ┌────────▼──┐  ┌──────▼────┐  ┌───▼────────┐
              │ ollama    │  │ ai-vision │  │ ai-comfyui │
              │ (11434)   │  │ vLLM      │  │ (profile)  │
              │ Qwen2.5-* │  │ Qwen2.5-VL│  │ SD/Flux    │
              └────┬──────┘  └───────────┘  └────────────┘
                   │ all three claim `gpus: all` ⚠
                   │
              ┌────▼──────┐                ┌────────────────┐
              │  qdrant   │                │ n8n + postgres │
              │  (6333)   │                │ + redis        │
              └───────────┘                └────────────────┘

DORMANT (in source, not in compose):
   router/  (15+ backups; superseded by orchestrator)
   rag-worker/  (not wired)
   Memory_Ingestion/  (separate git repo)
   traefik/  (only acme.json present; nginx is active proxy)
```

### Known issues

| Area | Issue | Phase to fix |
|---|---|---|
| GPU | ollama ↔ ai-vision contention not solved by current controller (only comfyui is evicted) | 2 |
| Compose | 5+ legacy variants (`.bak`, `.legacy.nim`, `.DISABLED`, `.locked`, `.elite`) at root | 1 |
| Secrets | `.env` is tracked; LibreChat JWT hard-coded in compose | 1 (move), 6 (rotate to sops) |
| Build | ComfyUI Dockerfile pinned to cu121 — incompatible with RTX 5090 (sm_120 needs cu128) | 2 |
| RAG | Qdrant collection created but no ingestion path; rag-worker exists but isn't run | 4 |
| Voice | No STT, no TTS, no audio loop | 3 |
| Agents | No framework; n8n is the only orchestration | 4 |
| Observability | No metrics, no logs aggregation | 7 (optional profile) |
| Code-side | router/ has 15+ backups indicating instability; superseded but not removed | 1 (archive) |

## Target state

```
                  ┌─────────────────────────────────────────────────────┐
                  │  Windows tray companion (Phase 3+)                  │
                  │  - hotword (Porcupine / openWakeWord)               │
                  │  - mic capture → WS to STT                          │
                  │  - speaker playback ← WS from TTS                   │
                  └──────────────┬──────────────────────────────────────┘
                                 │ localhost:WS
                                 ▼
┌────────────────────────────────────────────────────────────────────────┐
│ WSL2 / Docker Compose                                                  │
│                                                                        │
│  Traefik (80/443) ─── certs (Phase 6) ─── auth (Authelia)              │
│      │                                                                 │
│      ├─→ LibreChat (UI)                                                │
│      ├─→ orchestrator/api (FastAPI)  ──┬──→ LiteLLM ──┬─→ Ollama       │
│      │      │ pydantic-ai agents       │              ├─→ vLLM (LLM)   │
│      │      │ tool registry            │              └─→ llama.cpp    │
│      │      │ permissions/audit        │                               │
│      │      └─ GPU traffic controller ─┴─→ vLLM (Qwen2.5-VL)           │
│      │                                  └─→ ComfyUI (gen, profile)    │
│      ├─→ STT  (faster-whisper)                                         │
│      ├─→ TTS  (Kokoro / XTTS, consent-gated)                           │
│      ├─→ detect (Florence-2)                                           │
│      ├─→ rag-worker (ingest) ─── Qdrant + SQLite + JSONL               │
│      ├─→ n8n (low-code workflows)                                      │
│      └─→ Prometheus + Grafana + Loki (optional profile)                │
└────────────────────────────────────────────────────────────────────────┘
```

## Module table

| Module | Purpose | Status | Phase |
|---|---|---|---|
| `orchestrator/` | FastAPI gateway, GPU controller, agent host | live | maintained |
| `compose/` | Split compose files by concern (`base`, `gpu`, `voice`, `observability`) | new | 2 |
| `services/stt/` | faster-whisper streaming STT | new | 3 |
| `services/tts/` | Kokoro (default) + XTTS (consent-gated) | new | 3 |
| `services/detect/` | Florence-2 grounded detection | new | 5 |
| `services/rag-worker/` | move existing `rag-worker/` here, wire to compose | move | 4 |
| `clients/windows-tray/` | Audio I/O + hotword + tray menu | new | 3 |
| `memory/` | SQLite episodic + JSONL events + Qdrant wrappers | new | 4 |
| `safety/` | Provenance/C2PA, consent gating, redteam fixtures | new | 5, 7 |
| `infra/ansible/` | Host preflight, NVIDIA driver, Docker, WSL config | new | 6 |
| `bench/` | Latency / throughput / quality suites | new | 7 |
| `archive/` | Quarantined cruft (legacy compose, fix-* scripts, diag logs) | new | 1 |

## GPU allocation strategy

- **Default** (idle): no model resident.
- **Chat** (LLM only): Ollama up; vLLM-VL parked; ComfyUI parked.
- **Vision** (multimodal): vLLM-VL up; Ollama parked; ComfyUI parked.
- **Generation** (image/video/audio): ComfyUI up; LLM and VL parked.
- **Voice**: STT + TTS are tiny (≤2 GB each) and stay resident alongside any of the above.

The orchestrator's `gpu_controller.py` is the only component that calls `docker stop/start`. Phase 2 extends it to handle Ollama ↔ vLLM-LLM swaps; today it only manages ComfyUI.

## Job system (Phase 6): async dispatch via NATS + GPU leases

Image and video generation are long-running (5–60s). Previously they blocked the caller. Now they're enqueued:

**Control plane** (orchestrator, single instance):
- Owns the only `GPUTrafficController` instance.
- Runs a **reaper daemon** that reclaims expired GPU leases after TTL (default 600s).
- Exposes `/internal/gpu/{acquire,heartbeat,release}` for stateless workers.

**Execution plane** (job-worker, N replicas):
- Stateless container subscribing to NATS JetStream stream `JOBS` (subject `jobs.submit`).
- Per job: `POST /internal/gpu/acquire` → switch lane, get `{lease_id, fencing_token}` → execute (image/video) → `POST /internal/gpu/release` (with fencing token for safety).
- Heartbeat thread keeps the lease alive during long ComfyUI polls.
- Crash → no heartbeat → reaper reclaims lane after TTL → JetStream redelivers the unacked job to a replacement worker.

**NATS JetStream**:
- Stream `JOBS` on subject `jobs.submit` (work queue retention, replay, max-deliver retry).
- KV bucket `JOB_STATUS` stores job records (id, type, status, params, result, error, timestamps).

**Single-GPU caveat**: With one GPU, jobs serialize (max_ack_pending=1) regardless of worker replica count. Multiple workers buy crash resilience + non-GPU parallelism (provenance, post-processing), not throughput. True parallel inference needs a second GPU.

## Memory layer (Phase 7): fusion (vector + graph + recency)

The stack already had **semantic** memory (qdrant + `services/rag-worker`) and **episodic** memory (`orchestrator/memory/` SQLite turns + JSONL events). Phase 7 adds the missing **structural** half and unifies all three into one recall pipeline.

- **Graph memory** (`services/graph-memory`, port 9002, CPU-only): a FastAPI service over a SQLite graph (`nodes`/`edges`). On `/ingest` it asks the LiteLLM gateway (default `local-hermes`) to extract entities + relations and upserts them — re-ingesting a concept reinforces its node/edges (importance, mentions, edge weight) instead of duplicating. Exposes `/neighbors`, `/expand` (multi-hop BFS), `/search` (lexical seed lookup). No GPU footprint: extraction is delegated to ai-litellm, preserving the single-heavy-VRAM-service invariant.
- **Vector writeback**: `services/rag-worker` gained `/ingest_text` so short snippets (job summaries, notes) can be embedded + upserted without a file.
- **Fusion engine** (`orchestrator/memory/fusion.py`): the orchestrator *is* the decision layer, so fusion lives here rather than in its own container. `run_fusion(query)` = vector recall (rag-worker) + graph expansion (graph-memory) + exponential **recency decay**, merged and reranked by a weighted blend (`FUSION_W_*` envs). `write_memory(text)` dual-writes to both stores, best-effort.
- **Public surface**: `POST /v1/memory/ingest`, `POST /v1/memory/retrieve`, `GET /v1/memory/graph/{neighbors/{id},stats}`.
- **Job writeback**: the job-worker calls the internal `POST /internal/memory/job` after each job (gated by `params.memory_write`, default on). Successful jobs are recorded as an episodic turn **and** committed to fusion memory; failures stay in episodic/event logs only.
- **Obsidian sync**: `scripts/obsidian_sync.py` walks a vault and pushes notes through `/v1/memory/ingest` (incremental via an in-vault state file). Operational script, not a service — schedule it if you want continuous sync.

## API surface (target)

All HTTP, OpenAI-compatible where possible:

```
POST  /v1/chat/completions          (LiteLLM-routed, sync)
POST  /v1/embeddings                (bge-m3)
POST  /v1/audio/transcriptions      (Whisper-compat)
POST  /v1/audio/speech              (TTS, OpenAI-style)
POST  /v1/images/generations        (ComfyUI tool wrapper, sync; blocks caller)
POST  /v1/generate                  (unified dispatcher: chat→sync, image/video→async)
POST  /v1/jobs                      (lower-level async job enqueue)
GET   /v1/jobs/{job_id}             (poll async job status)
POST  /v1/detect                    (Florence-2)
POST  /v1/rag/ingest                (PDF, DOCX, txt, URL)
POST  /v1/rag/query
POST  /v1/agents/{name}/run
GET   /healthz, /readyz, /v1/models

(internal-only, for workers)
POST  /internal/gpu/acquire         (request GPU lease)
POST  /internal/gpu/heartbeat       (refresh lease TTL)
POST  /internal/gpu/release         (release lease with fencing token)
```

## Data layout

```
data/                  # all runtime state (git-ignored)
├── postgres/
├── qdrant/            # vector memory
├── n8n/               # workflow defs + creds
├── librechat/         # mongo dump + chat history
├── ollama/            # ollama models
├── comfyui/           # ComfyUI workflows + outputs
├── stt/               # whisper cache
├── tts/               # voice models (consented voices only)
├── memory/            # SQLite episodic + JSONL events (Phase 4)
└── nats/              # JetStream stream store + KV bucket state (Phase 6)

hf-cache/              # Hugging Face download cache (git-ignored, ~92 GB)
models/                # large local weights (git-ignored, ~15 GB)
```

## Safety architecture

- **Authn / authz** at Traefik (Authelia) for any externally-exposed endpoint.
- **Per-tool capability gates** in `orchestrator/permissions.py`: each tool declares an allowlist (paths, hosts, commands).
- **Consent tokens** for voice/face cloning are signed JSON files under `secrets/consent/`, with subject ID + scope + expiry.
- **Provenance**: every generated media file leaves the local FS only with a C2PA manifest attached.
- **Audit log**: all agent runs append to `data/memory/audit.jsonl` with prompt hash, tools used, outputs.

## Observability (Phase 7, optional profile)

- **Prometheus** scrapes `/metrics` from orchestrator, LiteLLM, vLLM, Qdrant.
- **Loki** ingests container logs via Promtail.
- **Grafana** dashboards: GPU utilization, model load times, agent latency, token throughput.
