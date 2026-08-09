#!/usr/bin/env bash
set -Eeuo pipefail

PASS(){ echo -e "✅  $1"; }
WARN(){ echo -e "⚠️  $1"; }
FAIL(){ echo -e "❌  $1"; exit 1; }
STEP(){ echo -e "\n🔹 $1"; }

trap 'FAIL "Script aborted unexpectedly (line $LINENO)"' ERR

BASE="$HOME/ai-os"
cd "$BASE"

STEP "0) Quick status"
docker compose ps | sed -n '1,120p' || true

STEP "1) Verify ComfyUI container is running"
docker ps --format '{{.Names}} {{.Status}}' | grep -E '^ai-comfyui ' >/dev/null \
  && PASS "ai-comfyui running" || FAIL "ai-comfyui not running"

STEP "2) Verify ComfyUI is reachable from HOST on :8188"
curl -fsS "http://localhost:8188/" >/dev/null \
  && PASS "Host -> ComfyUI UI reachable on http://localhost:8188" \
  || FAIL "Host cannot reach ComfyUI on :8188"

STEP "3) Verify ComfyUI API from HOST (system_stats)"
curl -fsS "http://localhost:8188/system_stats" | jq -e '.system.comfyui_version' >/dev/null \
  && PASS "Host -> ComfyUI /system_stats OK" \
  || FAIL "Host -> ComfyUI /system_stats failed"

STEP "4) Verify router container is running"
docker ps --format '{{.Names}} {{.Status}}' | grep -E '^ai-router ' >/dev/null \
  && PASS "ai-router running" || FAIL "ai-router not running"

STEP "5) Verify Router can reach ComfyUI over docker network (COMFY_URL inside router)"
docker exec -i ai-router python - <<'PY'
import os, urllib.request, sys
base = os.environ.get("COMFY_URL","http://comfyui:3001").rstrip("/")
url = base + "/system_stats"
try:
    data = urllib.request.urlopen(url, timeout=10).read()
    print("OK", url, "bytes=", len(data))
    sys.exit(0)
except Exception as e:
    print("FAIL", url, repr(e))
    sys.exit(1)
PY
PASS "Router -> ComfyUI reachable"

STEP "6) Confirm checkpoint exists in ComfyUI checkpoints dir"
docker exec -i ai-comfyui bash -lc "ls -lh /workspace/ComfyUI/models/checkpoints | sed -n '1,120p'" || true
docker exec -i ai-comfyui bash -lc "test -f /workspace/ComfyUI/models/checkpoints/v1-5-pruned-emaonly.safetensors" \
  && PASS "Checkpoint file present" || FAIL "Checkpoint missing inside container"

STEP "7) Enforce router uses INTERNAL ComfyUI URL (http://comfyui:3001) in docker-compose.yml"
python3 - <<'PY'
import pathlib, re
p = pathlib.Path.home()/ "ai-os"/"docker-compose.yml"
txt = p.read_text()

# Replace any COMFY_URL line in router env to internal service name
txt2 = re.sub(r'(?m)^\s*-\s*COMFY_URL=.*$', "      - COMFY_URL=http://comfyui:3001", txt)

if txt2 != txt:
    p.write_text(txt2)
    print("updated COMFY_URL in compose")
else:
    print("COMFY_URL already correct")
PY
PASS "Compose COMFY_URL enforced"

STEP "8) Recreate router (apply env changes)"
docker compose up -d --force-recreate --no-deps router
sleep 2
PASS "Router recreated"

STEP "9) Run txt2img through router; save PNG to shared/tests"
OUT="$BASE/data/shared/tests"
mkdir -p "$OUT"

RESP="$(curl -fsS http://localhost:8010/image/txt2img \
  -H "Content-Type: application/json" \
  -d '{"prompt":"a futuristic cybersecurity command center, cinematic lighting, ultra detailed, sharp focus","width":512,"height":512,"steps":12,"cfg":6.5,"ckpt_name":"v1-5-pruned-emaonly.safetensors"}' || true)"

# show response if it's not JSON or missing .image
echo "$RESP" | jq -e '.image' >/dev/null 2>&1 || { echo "$RESP" | jq -r '.' 2>/dev/null || echo "$RESP"; FAIL "Router did not return .image"; }

B64="$(echo "$RESP" | jq -r '.image')"
FILE="$OUT/image_test.png"
python3 - <<PY
import base64, pathlib
b64 = """$B64"""
path = pathlib.Path("$FILE")
path.write_bytes(base64.b64decode(b64))
print("wrote", path)
PY

PASS "Image generated and saved: $FILE"
echo -e "\n🎉 IMAGE PIPELINE VERIFIED"
