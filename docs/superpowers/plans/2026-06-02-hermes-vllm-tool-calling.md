# Hermes vLLM Tool-Calling Endpoint Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Serve NousResearch/Hermes-3-Llama-3.1-8B via vLLM with `--tool-call-parser hermes` so the Hermes agent framework receives real OpenAI `tool_calls` instead of JSON text, and add `make gaming` / `make ai` Makefile targets to free the GPU on demand.

**Architecture:** A new `ai-hermes-vllm` compose service joins the GPU tier at port 8007. LiteLLM's `local-hermes` entry is re-pointed from Ollama to this vLLM instance. The Makefile gains two targets that docker-stop/start all GPU-heavy containers. Ollama's keep-alive drops from 30 m to 5 m to stop large models squatting in VRAM between calls.

**Tech Stack:** vLLM (vllm/vllm-openai:latest), Docker Compose, LiteLLM gateway, GNU Make, NousResearch/Hermes-3-Llama-3.1-8B (bf16, ~16 GB VRAM).

---

## File Map

| File | Action | What changes |
|---|---|---|
| `compose/gpu.yml` | Modify | Add `ai-hermes-vllm` service; change `OLLAMA_KEEP_ALIVE` to `5m` |
| `litellm.config.yaml` | Modify | Re-point `local-hermes` to vLLM; add `local-hermes-ollama` fallback |
| `Makefile` | Modify | Add `gaming`, `ai` targets; update `.PHONY` and `help` |

No new files. No orchestrator changes. No GPU controller changes.

---

## Task 1: Tighten Ollama keep-alive

**Files:**
- Modify: `compose/gpu.yml` (the `OLLAMA_KEEP_ALIVE` env var in the `ollama` service, currently line 26)

This reduces the idle-eviction window for large Ollama models (especially qwen3-coder-next 79.7B)
from 30 minutes to 5 minutes, freeing VRAM sooner after use. Models remain fully callable on demand.

- [ ] **Step 1: Edit compose/gpu.yml**

In the `ollama` service `environment` block, change:
```yaml
      OLLAMA_KEEP_ALIVE: 30m
```
to:
```yaml
      OLLAMA_KEEP_ALIVE: 5m
```

- [ ] **Step 2: Validate compose config**

Run from WSL2 in `/home/workbench/ai-os`:
```bash
docker compose config -q
```
Expected: exits 0, no output. If it prints errors, fix the YAML indentation before continuing.

- [ ] **Step 3: Commit**

```bash
git add compose/gpu.yml
git commit -m "chore(ollama): reduce KEEP_ALIVE from 30m to 5m to free VRAM sooner"
```

---

## Task 2: Add ai-hermes-vllm service to compose/gpu.yml

**Files:**
- Modify: `compose/gpu.yml` (append new service block before the final network comment)

The service caps GPU memory at 60% (`--gpu-memory-utilization 0.60` = ~19.2 GB on a 32 GB card).
This covers model weights (~16 GB bf16) plus ~3 GB of KV cache — enough for 8192-token contexts
at home-rig concurrency levels. The remaining ~12 GB is available for Ollama models.

> **Note:** The design spec showed 0.50 but that leaves no KV-cache headroom for a 16 GB model.
> 0.60 is the corrected value.

- [ ] **Step 1: Append the service block to compose/gpu.yml**

Add the following block immediately before the final comment line
(`# \`ai-network\` is declared in compose/base.yml...`) in `compose/gpu.yml`:

```yaml
  # -----------------------------
  # AI-HERMES-VLLM — vLLM serving NousResearch/Hermes-3-Llama-3.1-8B
  # with --tool-call-parser hermes so the Hermes agent framework receives
  # real OpenAI tool_calls instead of JSON text output.
  # Always-on; use `make gaming` to stop it when you need the GPU.
  # First start downloads ~16 GB from HuggingFace into ./hf-cache.
  # -----------------------------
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

- [ ] **Step 2: Validate compose config**

```bash
docker compose config -q
```
Expected: exits 0. If you see `invalid interpolation format` or YAML errors, check indentation —
all service-level keys must be indented 2 spaces under `services:`.

- [ ] **Step 3: Commit**

```bash
git add compose/gpu.yml
git commit -m "feat(infra): add ai-hermes-vllm service with tool-call parser"
```

---

## Task 3: Update LiteLLM config

**Files:**
- Modify: `litellm.config.yaml`

Re-point `local-hermes` from Ollama to the new vLLM endpoint. Keep the Ollama path as
`local-hermes-ollama` so you have a fallback if vLLM is stopped for gaming.

- [ ] **Step 1: Replace the local-hermes entry in litellm.config.yaml**

Find the existing block:
```yaml
  - model_name: local-hermes
    litellm_params:
      model: ollama/hermes3:8b
      api_base: http://ai-ollama:11434
```

Replace it with:
```yaml
  - model_name: local-hermes
    litellm_params:
      model: openai/NousResearch/Hermes-3-Llama-3.1-8B
      api_base: http://ai-hermes-vllm:8000
      api_key: "none"

  - model_name: local-hermes-ollama
    litellm_params:
      model: ollama/hermes3:8b
      api_base: http://ai-ollama:11434
```

The `openai/` prefix tells LiteLLM to treat the upstream as an OpenAI-compatible endpoint.
`api_key: "none"` is required by LiteLLM even though vLLM needs no auth.

- [ ] **Step 2: Commit**

```bash
git add litellm.config.yaml
git commit -m "feat(litellm): route local-hermes to vLLM tool-call endpoint"
```

---

## Task 4: Add gaming / ai Makefile targets

**Files:**
- Modify: `Makefile` (`.PHONY` line, `help` target, new targets at the end)

- [ ] **Step 1: Add gaming and ai to .PHONY**

Find line 1:
```makefile
.PHONY: help up down ps logs bench status health restart clean preflight
```
Replace with:
```makefile
.PHONY: help up down ps logs bench status health restart clean preflight gaming ai
```

- [ ] **Step 2: Add gaming and ai to the help text**

In the `help` target, find:
```makefile
	@echo "  make rotate-secrets  Regenerate API keys and consent token (INTERACTIVE)"
	@echo ""
```
Replace with:
```makefile
	@echo "  make rotate-secrets  Regenerate API keys and consent token (INTERACTIVE)"
	@echo "  make gaming          Stop GPU services so you can game (frees ~22 GB VRAM)"
	@echo "  make ai              Restore GPU services after gaming"
	@echo ""
```

- [ ] **Step 3: Add the two targets at the end of the Makefile**

Append before the final `.SILENT:` line:
```makefile
gaming:
	@echo "Stopping GPU services — GPU is yours."
	docker stop ai-hermes-vllm ai-ollama ai-detect || true

ai:
	@echo "Restoring AI stack..."
	docker start ai-detect ai-ollama ai-hermes-vllm || true
	@echo "Hermes vLLM ready in ~45s (model cached in hf-cache)."

```

> **Critical:** Makefile recipe lines MUST use a real TAB character, not spaces. Most editors
> will insert a tab if you press Tab at the start of the line. If you see `*** missing separator`
> errors when running make, the indentation is spaces — replace with tabs.

- [ ] **Step 4: Smoke-test the Makefile parses**

```bash
make --dry-run gaming
```
Expected output (`--dry-run` shows commands without running them, `@` prefix is stripped):
```
echo "Stopping GPU services — GPU is yours."
docker stop ai-hermes-vllm ai-ollama ai-detect || true
```
If you see `Makefile:N: *** missing separator. Stop.`, fix tab indentation on that line.

- [ ] **Step 5: Commit**

```bash
git add Makefile
git commit -m "feat(make): add gaming/ai targets to free GPU on demand"
```

---

## Task 5: Start the service and verify it loads

All commands below run from WSL2 in `/home/workbench/ai-os`.

> **First-run warning:** vLLM will download NousResearch/Hermes-3-Llama-3.1-8B (~16 GB) from
> HuggingFace into `./hf-cache` on first start. This takes 10–20 minutes depending on your
> connection. Subsequent starts (model already in cache) take ~45 seconds.

- [ ] **Step 1: Bring up the new service**

```bash
docker compose up -d ai-hermes-vllm
```
Expected: `Container ai-hermes-vllm  Started`

- [ ] **Step 2: Tail the logs and wait for the ready signal**

```bash
docker logs -f ai-hermes-vllm 2>&1 | grep -E "(INFO|ERROR|Started server|Uvicorn|model loaded)"
```
Watch for a line like:
```
INFO:     Started server process
INFO:     Uvicorn running on http://0.0.0.0:8000
```
or:
```
INFO 06-02 ... vllm_engine.py:xxx] # GPU blocks: NNN, # CPU blocks: NNN
```
If you see `CUDA out of memory`, the VRAM budget was exceeded — see Troubleshooting below.
Press Ctrl+C to exit the log tail once you see the ready signal.

- [ ] **Step 3: Confirm the model endpoint responds**

```bash
curl -s http://localhost:8007/v1/models | python3 -m json.tool
```
Expected: JSON with `"id": "NousResearch/Hermes-3-Llama-3.1-8B"` in the models list.

- [ ] **Step 4: Restart LiteLLM to pick up the config change**

```bash
docker compose restart ai-litellm
```
Wait ~10 s, then verify:
```bash
docker logs ai-litellm 2>&1 | tail -5
```
Expected: no errors; `Uvicorn running on` or `LiteLLM proxy started`.

- [ ] **Step 5: Confirm LiteLLM routes local-hermes to vLLM**

```bash
curl -s http://localhost:4000/v1/models | python3 -c "
import json, sys
data = json.load(sys.stdin)
models = [m['id'] for m in data.get('data', [])]
print('local-hermes present:', 'local-hermes' in models)
print('All models:', models)
"
```
Expected: `local-hermes present: True`

---

## Task 6: Verify tool-call behavior end-to-end

All commands below run from WSL2 in `/home/workbench/ai-os`.

- [ ] **Step 1: Direct vLLM tool-call test**

This confirms vLLM returns a real `tool_calls` array (not JSON text).

```bash
curl -s http://localhost:8007/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "NousResearch/Hermes-3-Llama-3.1-8B",
    "messages": [{"role": "user", "content": "What is the weather in Austin, TX?"}],
    "tools": [{
      "type": "function",
      "function": {
        "name": "get_weather",
        "description": "Get current weather for a city",
        "parameters": {
          "type": "object",
          "properties": {
            "city": {"type": "string", "description": "City name"}
          },
          "required": ["city"]
        }
      }
    }],
    "tool_choice": "auto"
  }' | python3 -c "
import json, sys
resp = json.load(sys.stdin)
msg = resp['choices'][0]['message']
tool_calls = msg.get('tool_calls')
if tool_calls:
    print('PASS: tool_calls present')
    print('Function:', tool_calls[0]['function']['name'])
    print('Arguments:', tool_calls[0]['function']['arguments'])
elif msg.get('content'):
    print('FAIL: got plain text instead of tool_calls:')
    print(msg['content'][:200])
else:
    print('UNEXPECTED response shape:', json.dumps(resp, indent=2)[:400])
"
```
Expected:
```
PASS: tool_calls present
Function: get_weather
Arguments: {"city": "Austin, TX"}
```

- [ ] **Step 2: LiteLLM routing test (same call via gateway)**

```bash
curl -s http://localhost:4000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "local-hermes",
    "messages": [{"role": "user", "content": "What is the weather in Austin, TX?"}],
    "tools": [{
      "type": "function",
      "function": {
        "name": "get_weather",
        "description": "Get current weather for a city",
        "parameters": {
          "type": "object",
          "properties": {
            "city": {"type": "string", "description": "City name"}
          },
          "required": ["city"]
        }
      }
    }],
    "tool_choice": "auto"
  }' | python3 -c "
import json, sys
resp = json.load(sys.stdin)
msg = resp['choices'][0]['message']
tool_calls = msg.get('tool_calls')
print('PASS via LiteLLM:' if tool_calls else 'FAIL via LiteLLM: no tool_calls')
if tool_calls:
    print('Function:', tool_calls[0]['function']['name'])
"
```
Expected: `PASS via LiteLLM:` followed by the function name.

- [ ] **Step 3: Test gaming mode**

```bash
make gaming
```
Expected output:
```
Stopping GPU services — GPU is yours.
```
Verify VRAM is freed:
```bash
nvidia-smi --query-gpu=memory.used,memory.free --format=csv,noheader
```
Expected: `memory.used` drops to ~0.5–1 GB (just CUDA driver overhead — `make gaming` stops
ai-hermes-vllm, ai-ollama, AND ai-detect, so no AI service holds VRAM).

- [ ] **Step 4: Test ai mode restore**

```bash
make ai
```
Expected output:
```
Restoring AI stack...
Hermes vLLM ready in ~45s (model cached in hf-cache).
```
After ~45 s, re-run the tool-call test from Step 1 to confirm the service is back.

---

## Troubleshooting

**`CUDA out of memory` on vLLM startup:**
Lower `--gpu-memory-utilization` in `compose/gpu.yml` to `0.55`, then:
```bash
docker compose up -d ai-hermes-vllm
```
At 0.55 × 32 GB = 17.6 GB, model weights (16 GB) fit with ~1.6 GB KV cache. This limits
concurrency but is fine for single-user use.

**LiteLLM returns 502 for local-hermes:**
vLLM may still be loading. Check:
```bash
docker logs ai-hermes-vllm 2>&1 | tail -10
```
If the model is loading, wait and retry. If crashed, check for OOM errors.

**`make gaming` says `No such container`:**
Run `docker compose up -d` first to create all containers, then retry.

**tool_calls is null / plain text still returned via LiteLLM:**
LiteLLM may have cached the old routing. Restart it:
```bash
docker compose restart ai-litellm
```
Then retry the Step 2 curl.

---

## Rollback

To revert `local-hermes` back to Ollama:

1. In `litellm.config.yaml`, swap the `local-hermes` and `local-hermes-ollama` entries back.
2. `docker compose restart ai-litellm`
3. `docker stop ai-hermes-vllm` (or leave it running — it won't be called)
