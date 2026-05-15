# ai-os Runbook

Incident playbooks for common failure modes. Each section: symptoms → diagnosis → fix → verification.

---

## GPU stuck / OOM

**Symptoms**
- `nvidia-smi` shows VRAM pinned at near-full with no active process.
- Models fail to load with `CUDA out of memory`.
- New requests timeout while old containers report healthy.

**Diagnosis**
```bash
nvidia-smi
docker stats --no-stream
make status
```
Identify the container hogging VRAM. The GPU traffic controller (`orchestrator/gpu_controller.py`) only evicts `ai-comfyui`; if a different service holds memory, it must be restarted manually.

**Fix**
1. If `ai-comfyui` is the culprit:
   ```bash
   docker compose stop ai-comfyui
   ```
2. If `ai-vision` or `ollama` is stuck:
   ```bash
   docker compose restart ai-vision
   # or
   docker compose restart ollama
   ```
3. If all else fails, full reset:
   ```bash
   docker compose down
   nvidia-smi --gpu-reset  # may require sudo
   docker compose up -d
   ```

**Verification**
```bash
make health
curl -s http://127.0.0.1:8001/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"local-llm","messages":[{"role":"user","content":"ok?"}]}'
```

---

## Model fails to load

**Symptoms**
- Service shows `Up` but `/healthz` returns `ready: false`.
- Container logs show `huggingface_hub` retry warnings or `OOM`.

**Diagnosis**
```bash
docker logs ai-detect 2>&1 | tail -50
docker logs ai-vision 2>&1 | tail -50
ls -lh hf-cache/
df -h hf-cache/
```

**Common causes**
- HF download interrupted → partial files in `hf-cache/`.
- Out of disk under `hf-cache/`.
- For Florence-2: transformers >= 4.46 SDPA dispatch incompat (fixed in commit 0c50506 via `attn_implementation="eager"`).

**Fix**
1. Verify disk: `df -h .`
2. Clear partial download if size mismatch:
   ```bash
   docker compose stop ai-detect
   rm -rf hf-cache/<corrupted-model-dir>
   docker compose up -d ai-detect
   ```
3. Tail logs as the service restarts:
   ```bash
   docker logs -f ai-detect
   ```

---

## Voice clone refuses to start

**Symptoms**
- `ai-tts-clone` exits immediately after `docker compose up`.
- Logs show: `REFUSING TO START: CONSENT_VOICE_CLONE != '1'`

**Diagnosis**
This is intentional — the voice-clone service refuses startup unless explicit consent flags are set. See [CLAUDE.md](../CLAUDE.md) "Hard rules".

**Fix**
1. Confirm you have legal right to clone the target voice.
2. Set in `.env`:
   ```
   CONSENT_VOICE_CLONE=1
   AIOS_CONSENT_HMAC_KEY=<long random>
   ```
3. Mint a per-subject consent token:
   ```bash
   python -m safety.consent mint \
     --subject me-2026-05 \
     --sample voice.wav \
     --expires 2027-05-09
   ```
4. Bring up explicitly:
   ```bash
   docker compose -f docker-compose.yml -f compose/voice-clone.yml \
     --profile voice-clone up -d ai-tts-clone
   ```

---

## Compose config errors

**Symptoms**
- `docker compose ps` errors out with YAML parse issues.
- `docker compose up` fails before any container starts.

**Diagnosis**
```bash
docker compose config -q
docker compose config | head -50
```

**Common causes**
- Trailing tabs in a heredoc-written YAML file.
- A new service in `compose/*.yml` without `networks: [ai-network]`.
- Missing `.env` value referenced as `${VAR:?required}`.

**Fix**
1. Show the offending line:
   ```bash
   docker compose config 2>&1 | grep -A2 -i error
   ```
2. Fix YAML; re-validate.

---

## Disk full under hf-cache/

**Symptoms**
- New model pulls fail with `No space left on device`.
- `df -h` shows < 5 GB free.

**Fix**
1. List largest cached models:
   ```bash
   du -h hf-cache/ | sort -h | tail -10
   ```
2. Remove a model you're not using:
   ```bash
   rm -rf hf-cache/models--<author>--<name>
   ```
3. (Optional) Switch `HF_HOME` to a larger volume — update `.env` and recreate services.

---

## Secret rotation

**When to rotate**
- Quarterly cadence; or
- After suspected leak; or
- When changing team membership.

**How**
```bash
make rotate-secrets
docker compose down && docker compose up -d
```

**What is NOT rotated** (manual action required):
- `OPENAI_API_KEY` — rotate in platform.openai.com
- `ANTHROPIC_API_KEY` — rotate in console.anthropic.com
- `NGC_API_KEY` — rotate in ngc.nvidia.com
- `CF_API_KEY` — rotate in Cloudflare dashboard

**Warning**: rotating `AIOS_CONSENT_HMAC_KEY` invalidates every existing voice/face consent token. Re-mint after rotation.

---

## Where to look first

| Symptom | First place to check |
|---|---|
| Chat returns generic error | `docker logs ai-orchestrator` |
| Image gen never returns | `docker logs ai-comfyui` |
| STT garbled | `docker logs ai-stt` + verify ffmpeg in image |
| Detect 503 | `docker logs ai-detect` (often: model still warming) |
| Health endpoint 200 but request 500 | `docker logs <service>` while replaying request |
| Everything slow | `nvidia-smi`, `docker stats --no-stream`, `make status` |
