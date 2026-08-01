#!/usr/bin/env bash
set -Eeuo pipefail

PASS(){ echo -e "✅  $1"; }
WARN(){ echo -e "⚠️  $1"; }
FAIL(){ echo -e "❌  $1"; exit 1; }
STEP(){ echo -e "\n🔹 $1"; }

trap 'FAIL "Script aborted (line $LINENO). Last command: $BASH_COMMAND"' ERR

BASE="$HOME/ai-os"
cd "$BASE"
TESTDIR="$BASE/data/shared/tests"
mkdir -p "$TESTDIR"

need_cmd(){ command -v "$1" >/dev/null 2>&1 || FAIL "Missing command: $1"; }

STEP "0) Prereqs"
need_cmd docker
need_cmd curl
need_cmd jq
PASS "Prereqs OK"

STEP "1) Backup docker-compose.yml"
cp -a docker-compose.yml "docker-compose.yml.bak.$(date +%Y%m%d_%H%M%S)"
PASS "Backed up docker-compose.yml"

STEP "2) Create baked router image (Dockerfile + requirements pinned)"
mkdir -p router

# requirements pinned (you can tighten versions later)
cat > router/requirements.txt <<'REQ'
fastapi==0.128.0
uvicorn==0.40.0
httpx==0.28.1
pydantic==2.12.5
python-multipart==0.0.21
piper-tts==1.3.0
REQ

# minimal Dockerfile (no runtime pip installs)
cat > router/Dockerfile <<'DOCKER'
FROM python:3.12-slim
WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends ca-certificates curl && rm -rf /var/lib/apt/lists/*
COPY requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir -r /app/requirements.txt
COPY main.py /app/main.py
EXPOSE 8010
CMD ["uvicorn","main:app","--host","0.0.0.0","--port","8010"]
DOCKER

PASS "Router Dockerfile + requirements created"

STEP "3) Patch docker-compose.yml: use baked router image + add healthchecks"
# Write a new compose file in-place using a small python patcher for safety
python3 - <<'PY'
import yaml, sys, pathlib
p = pathlib.Path("docker-compose.yml")
data = yaml.safe_load(p.read_text())

svc = data["services"]

# Ensure router uses build + image (baked)
router = svc["router"]
router.pop("command", None)  # remove runtime pip install command if present
router["build"] = {"context": "./router"}
router["image"] = "ai-os-router:latest"

# Healthchecks (router, comfyui, vllm)
router["healthcheck"] = {
  "test": ["CMD", "curl", "-fsS", "http://localhost:8010/health"],
  "interval": "10s",
  "timeout": "5s",
  "retries": 12,
  "start_period": "20s"
}

# comfyui internal port is 3001 in your mapping (host 8188 -> container 3001)
comfy = svc.get("comfyui", {})
comfy["healthcheck"] = {
  "test": ["CMD", "curl", "-fsS", "http://localhost:3001/system_stats"],
  "interval": "15s",
  "timeout": "10s",
  "retries": 20,
  "start_period": "30s"
}

vllm = svc.get("vllm", {})
vllm["healthcheck"] = {
  "test": ["CMD", "curl", "-fsS", "http://localhost:8000/v1/models"],
  "interval": "10s",
  "timeout": "5s",
  "retries": 20,
  "start_period": "20s"
}

svc["comfyui"] = comfy
svc["vllm"] = vllm
svc["router"] = router

p.write_text(yaml.safe_dump(data, sort_keys=False))
PY

PASS "docker-compose.yml patched (router baked + healthchecks)"

STEP "4) Rebuild/recreate router"
docker compose up -d --build router
PASS "Router rebuilt + restarted"

STEP "5) Wait for healthchecks"
# Router
for i in {1..60}; do
  if curl -fsS http://localhost:8010/health >/dev/null; then PASS "Router healthy"; break; fi
  sleep 2
  [[ $i -eq 60 ]] && FAIL "Router never became healthy"
done
# ComfyUI
for i in {1..90}; do
  if curl -fsS http://localhost:8188/system_stats >/dev/null; then PASS "ComfyUI API reachable"; break; fi
  sleep 2
  [[ $i -eq 90 ]] && FAIL "ComfyUI never became reachable"
done
# vLLM
for i in {1..60}; do
  if curl -fsS http://localhost:8000/v1/models >/dev/null; then PASS "vLLM responding"; break; fi
  sleep 2
  [[ $i -eq 60 ]] && FAIL "vLLM never responded"
done

STEP "6) Create single contract test runner (LLM + Image + TTS)"
cat > "$BASE/phase2-test-all.sh" <<'TEST'
#!/usr/bin/env bash
set -Eeuo pipefail
PASS(){ echo -e "✅  $1"; }
FAIL(){ echo -e "❌  $1"; exit 1; }
STEP(){ echo -e "\n=== $1 ==="; }

BASE="$HOME/ai-os"
TESTDIR="$BASE/data/shared/tests"
mkdir -p "$TESTDIR"

STEP "LLM CONTRACT"
resp="$(curl -fsS http://localhost:8010/text/chat -H "Content-Type: application/json" \
  -d '{"provider":"vllm","model":"qwen2.5-coder","prompt":"Reply with exactly: OK","temperature":0.0}' | jq -r '.text // empty')"
[[ "$resp" == "OK" ]] && PASS "LLM responded OK" || FAIL "LLM failed (got: $resp)"

STEP "IMAGE CONTRACT"
out="$TESTDIR/phase2_router_image.png"
curl -fsS --max-time 600 http://localhost:8010/image/txt2img -H "Content-Type: application/json" \
  -d '{"prompt":"a cyberpunk server room glowing neon, ultra detailed, sharp focus","width":768,"height":768,"steps":20,"cfg":7.0,"ckpt_name":"v1-5-pruned-emaonly.safetensors"}' \
  | (python3 - <<'PY'
import sys, json, base64
raw = sys.stdin.buffer.read()
# if it's PNG bytes, write directly
if raw[:8] == b"\x89PNG\r\n\x1a\n":
    open(sys.argv[1],"wb").write(raw); print("png"); sys.exit(0)
# else JSON
obj = json.loads(raw.decode("utf-8","ignore"))
b64 = obj.get("image") or obj.get("png_b64")
if b64:
    open(sys.argv[1],"wb").write(base64.b64decode(b64)); print("b64"); sys.exit(0)
path = obj.get("path") or obj.get("file")
if path:
    import shutil, os
    if os.path.exists(path):
        shutil.copyfile(path, sys.argv[1]); print("path"); sys.exit(0)
raise SystemExit(2)
PY
  "$out" ) >/dev/null
[[ -s "$out" ]] && PASS "Image generated: $out" || FAIL "Image output missing/empty"

STEP "TTS CONTRACT"
wav="$TESTDIR/phase2_tts.wav"
curl -fsS --max-time 120 http://localhost:8010/audio/tts -H "Content-Type: application/json" \
  -d '{"text":"Phase 2 test: audio works."}' > "$wav"
# basic RIFF/WAVE signature check
python3 - <<PY
import sys
p=sys.argv[1]
b=open(p,'rb').read(12)
assert b[:4]==b'RIFF' and b[8:12]==b'WAVE', "Not a WAV file"
print("ok")
PY "$wav" >/dev/null
PASS "Audio generated: $wav"

echo -e "\n🎉 ALL CONTRACT TESTS PASSED"
TEST
chmod +x "$BASE/phase2-test-all.sh"
PASS "Created ./phase2-test-all.sh"

STEP "7) Run tests now"
"$BASE/phase2-test-all.sh"
PASS "Phase 2 hardening complete"
