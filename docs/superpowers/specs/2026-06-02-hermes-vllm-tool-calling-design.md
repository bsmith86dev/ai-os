# Hermes vLLM Tool-Calling Endpoint — Design Spec
**Date:** 2026-06-02  
**Status:** Approved  

## Problem

The `local-hermes` model (hermes3:8b served via Ollama → LiteLLM) does not produce real OpenAI
`tool_calls` when the Hermes agent framework sends tool schemas. Instead it emits JSON text that
resembles a tool call. Hermes only executes responses with proper `tool_calls` fields, so the
session ends with 0 tool turns executed.

Root cause: Ollama does not implement a tool-call parser for the Hermes function-calling format.
vLLM does, via `--tool-call-parser hermes`.

## Goal

Serve `NousResearch/Hermes-3-Llama-3.1-8B` through vLLM with the Hermes tool-call parser enabled,
register it as `local-hermes` in LiteLLM, and expose `make gaming` / `make ai` Makefile targets
so the user can free the GPU for gaming without tearing down the whole stack.

## Non-goals

- Changes to ai-agents-lab (it continues calling `local-hermes` unchanged)
- Changes to the orchestrator API or agent framework
- Serving quantized weights (bf16 native quality is preferred; quantization can be added later)
- Replacing Ollama entirely (Ollama remains for non-tool-calling local models)

## Architecture

```
ai-agents-lab (lab-hermes)
  → LiteLLM :4000  (model: local-hermes)
  → ai-hermes-vllm :8007  (vLLM + --tool-call-parser hermes)
  → NousResearch/Hermes-3-Llama-3.1-8B  (bf16, ~16 GB VRAM)
```

Gaming mode:
```
make gaming  →  docker stop ai-hermes-vllm ai-ollama ai-detect
             →  frees ~22-24 GB VRAM
make ai      →  docker start ai-detect ai-ollama ai-hermes-vllm
             →  stack restored; Hermes model ready in ~45 s
```

## VRAM Budget

| Service | VRAM when active | Notes |
|---|---|---|
| ai-hermes-vllm (Hermes-3 8B bf16) | ~16 GB | always-on |
| ai-ollama (one model at a time) | up to ~12 GB | 5 min idle eviction |
| ai-detect (Florence-2-base) | ~1 GB | always-on |
| ai-vision (Qwen2.5-VL-7B) | ~8 GB | parked; GPU controller starts on demand |
| ai-comfyui (Stable Diffusion) | ~8–16 GB | profile=gen only; GPU controller evicts others first |
| ai-stt (Whisper) | 0 GB | CPU-only |
| ai-tts (Kokoro/Piper) | 0 GB | CPU-only |
| **Normal operation worst-case** | **~29 GB** | hermes-vllm + ollama + detect |

ComfyUI and ai-vision remain fully callable. When either is needed, the GPU controller evicts
the appropriate service first (currently configured to evict ai-comfyui; ai-vision is parked
manually). The `--gpu-memory-utilization 0.60` cap on ai-hermes-vllm ensures it does not
consume all remaining VRAM and block the eviction/restore cycle.

`OLLAMA_KEEP_ALIVE` drops from `30m` to `5m` so qwen3-coder-next (79.7B, loaded split across
VRAM+RAM) evicts from VRAM 25 minutes sooner after each use. It remains callable on demand.

## Components

### 1. `compose/gpu.yml` — new service

```yaml
ai-hermes-vllm:
  image: vllm/vllm-openai:latest
  container_name: ai-hermes-vllm
  restart: unless-stopped
  gpus: all
  shm_size: "8g"
  environment:
    - NVIDIA_VISIBLE_DEVICES=all
    - HF_HOME=/cache
    - HUGGING_FACE_HUB_TOKEN=${HF_TOKEN:-}
  command: >
    NousResearch/Hermes-3-Llama-3.1-8B
    --host 0.0.0.0
    --port 8000
    --dtype bfloat16
    --max-model-len 8192
    --gpu-memory-utilization 0.60
    --enable-auto-tool-choice
    --tool-call-parser hermes
  ports:
    - "127.0.0.1:8007:8000"
  volumes:
    - ./hf-cache:/cache
  networks:
    - ai-network
```

Notes:
- `--gpu-memory-utilization 0.60` caps the service at ~19.2 GB (60% of 32 GB), covering model
  weights (~16 GB bf16) plus ~3 GB of KV cache. The remaining ~12 GB is available for Ollama.
- `HF_HOME=/cache` maps to `./hf-cache` on the host. vLLM downloads the model on first start if
  not already cached. Subsequent starts load from disk.
- `HF_TOKEN` is read from `.env` so gated models can be accessed if needed in future.
- Port bound to loopback only (`127.0.0.1:8007`) — consistent with STT, TTS, detect pattern.
- `shm_size: "8g"` matches the existing ai-vision service.

### 2. `compose/gpu.yml` — Ollama keep-alive

Change `OLLAMA_KEEP_ALIVE` from `30m` to `5m`. No other Ollama config changes.

### 3. `litellm.config.yaml` — re-point local-hermes

```yaml
# primary: vLLM with tool-call parser
- model_name: local-hermes
  litellm_params:
    model: openai/NousResearch/Hermes-3-Llama-3.1-8B
    api_base: http://ai-hermes-vllm:8000
    api_key: "none"

# fallback: Ollama (no tool-call parser — for plain chat when vLLM is stopped)
- model_name: local-hermes-ollama
  litellm_params:
    model: ollama/hermes3:8b
    api_base: http://ai-ollama:11434
```

### 4. `Makefile` — gaming / ai targets

```makefile
## GPU mode targets
gaming:
	@echo "Stopping GPU services — GPU is yours."
	docker stop ai-hermes-vllm ai-ollama ai-detect || true

ai:
	@echo "Restoring AI stack..."
	docker start ai-detect ai-ollama ai-hermes-vllm || true
	@echo "Hermes vLLM will be ready in ~45s (model stays cached in hf-cache)."
```

Update the `help` target to document these two new targets.

## Files Changed

| File | Change |
|---|---|
| `compose/gpu.yml` | Add `ai-hermes-vllm` service block; `OLLAMA_KEEP_ALIVE: 5m` |
| `litellm.config.yaml` | Re-point `local-hermes` → vLLM; add `local-hermes-ollama` |
| `Makefile` | Add `gaming`, `ai` targets; update `help` text |

## First-Run Bootstrap

On first `docker compose up`, vLLM will download `NousResearch/Hermes-3-Llama-3.1-8B` (~16 GB)
into `./hf-cache`. This is a one-time cost. Subsequent container starts load from the local cache
in under 60 s. If `HF_TOKEN` is set in `.env`, gated models are accessible. No token is required
for this model.

## Verification

Run these from inside WSL2 (Windows-side curl cannot reach the Docker bridge network).

After applying changes:

```bash
# 1. Confirm vLLM is up and model is loaded
curl http://localhost:8007/v1/models

# 2. Confirm tool_calls are returned (not JSON text)
curl http://localhost:8007/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "NousResearch/Hermes-3-Llama-3.1-8B",
    "messages": [{"role":"user","content":"What is the weather in Austin?"}],
    "tools": [{"type":"function","function":{"name":"get_weather","description":"Get weather","parameters":{"type":"object","properties":{"city":{"type":"string"}},"required":["city"]}}}]
  }'
# Expect: choices[0].message.tool_calls array (not plain text)

# 3. Confirm LiteLLM routes local-hermes to vLLM
curl http://localhost:4000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"local-hermes","messages":[{"role":"user","content":"ping"}]}'

# 4. Test gaming mode
make gaming
nvidia-smi  # expect ~0-2 GB VRAM used
make ai
```

## Rollback

```bash
# Revert local-hermes to Ollama in litellm.config.yaml
# docker compose restart ai-litellm
```
