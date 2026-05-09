---
description: Register a new model in litellm.config.yaml and warm its cache
argument-hint: <provider>/<model-id>  e.g. ollama/llama3.1:70b  or  hf/Qwen/Qwen2.5-Coder-32B-Instruct
allowed-tools: Read, Edit, Bash(curl:*), Bash(docker exec:*), Bash(huggingface-cli:*)
---

Register a new model end-to-end. Argument: `$ARGUMENTS`.

Parse `$ARGUMENTS` as `<provider>/<model-id>` where provider ∈ `{ollama, vllm, hf}`. Refuse anything else and explain.

## Steps

### 1. Verify it isn't already registered
Read `litellm.config.yaml`. If a `model_list` entry already names this model, stop and report.

### 2. Append a `model_list` entry with provider-appropriate defaults

- **`ollama/<id>`**:
  ```yaml
  - model_name: ollama/<id>
    litellm_params:
      model: ollama/<id>
      api_base: http://ai-ollama:11434
  ```
- **`vllm/<id>`**: route through the existing vLLM service (port 8000 inside the network). Confirm `VLLM_REASONING_MODEL` matches; if not, the user may need to update `.env` and restart that service.
- **`hf/<repo>`**: no LiteLLM entry — this provider is just a pre-warm of the local HF cache.

### 3. Pre-warm the cache

- **ollama**: `docker exec ai-ollama ollama pull <id>`
- **vllm**: instruct the user to `docker compose up -d --force-recreate ai-vision` after editing `.env`
- **hf**: `HF_HOME=./hf-cache huggingface-cli download <repo>` (depends on `huggingface_hub` being installed locally)

### 4. Test the route

```bash
curl -sf http://localhost:8001/v1/chat/completions \
  -H 'content-type: application/json' \
  -d '{"model":"<provider>/<id>","messages":[{"role":"user","content":"ok"}],"stream":false}' | head -c 4000
```

If it returns a chat completion, success. If it 404s or errors, undo the YAML edit and report.

### 5. Report

- The new `model_list` entry (path + line)
- VRAM footprint estimate if known
- Whether the model loaded on first call (latency observation)

## Don't

- Don't commit.
- Don't run model evaluations or benchmarks — that's `/aios-bench`'s job.
- Don't pull a model >24 GB without confirming with the user — RTX 5090 has 32 GB but other services need headroom.
