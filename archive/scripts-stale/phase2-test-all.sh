#!/usr/bin/env bash
set -Eeuo pipefail

PASS(){ echo -e "✅  $1"; }
WARN(){ echo -e "⚠️  $1"; }
FAIL(){ echo -e "❌  $1"; exit 1; }
STEP(){ echo -e "\n🔹 $1"; }

trap 'FAIL "Script aborted (line $LINENO). Last command: $BASH_COMMAND"' ERR

BASE="$HOME/ai-os"
TESTDIR="$BASE/data/shared/tests"
mkdir -p "$TESTDIR"

need_cmd(){ command -v "$1" >/dev/null 2>&1 || FAIL "Missing command: $1"; }

STEP "0) Prereqs"
need_cmd curl
need_cmd docker
need_cmd python3
PASS "Prereqs OK"

STEP "1) Service health checks"
curl -fsS http://localhost:8010/health >/dev/null && PASS "Router healthy" || FAIL "Router /health failed"
curl -fsS http://localhost:8000/v1/models >/dev/null && PASS "vLLM responding" || FAIL "vLLM /v1/models failed"
curl -fsS http://localhost:8188/system_stats >/dev/null && PASS "ComfyUI responding" || FAIL "ComfyUI /system_stats failed"
PASS "Core services reachable"

STEP "2) LLM CONTRACT"
LLM_OUT="$(curl -fsS http://localhost:8010/text/chat \
  -H "Content-Type: application/json" \
  -d '{"provider":"vllm","model":"qwen2.5-coder","prompt":"Reply ONLY with OK","temperature":0.0}' \
  | python3 -c 'import sys,json; print(json.load(sys.stdin).get("text",""))' || true)"

[[ "$LLM_OUT" == "OK" ]] && PASS "LLM responded OK" || FAIL "LLM contract failed. Got: '$LLM_OUT'"

STEP "3) IMAGE CONTRACT (robust)"
OUT_PNG="$TESTDIR/phase2_router_image.png"
RESP_BIN="$TESTDIR/phase2_router_image_response.bin"
RESP_HDR="$TESTDIR/phase2_router_image_headers.txt"

# hit router endpoint and capture status, headers, body
HTTP_CODE="$(curl -sS --max-time 600 \
  -D "$RESP_HDR" \
  -o "$RESP_BIN" \
  -w "%{http_code}" \
  http://localhost:8010/image/txt2img \
  -H "Content-Type: application/json" \
  -d '{"prompt":"a futuristic cybersecurity command center, cinematic lighting, ultra detailed, sharp focus","width":768,"height":768,"steps":20,"cfg":7.0,"ckpt_name":"v1-5-pruned-emaonly.safetensors"}' \
  || true)"

[[ -n "${HTTP_CODE:-}" ]] || FAIL "No HTTP code returned from router image endpoint"
[[ "$HTTP_CODE" == "200" ]] || {
  echo "---- IMAGE HTTP $HTTP_CODE ----"
  echo "---- headers ----"; tail -n 50 "$RESP_HDR" || true
  echo "---- body (first 1KB printable) ----"
  head -c 1024 "$RESP_BIN" | sed 's/[^[:print:]\t]/./g' || true
  FAIL "Router image endpoint returned HTTP $HTTP_CODE"
}

[[ -s "$RESP_BIN" ]] || FAIL "Router returned HTTP 200 but body is empty"

# decode: accept PNG bytes OR JSON {image|png_b64|path|file}
python3 - <<PY
import base64, json, os, shutil, sys
from pathlib import Path

resp = Path("$RESP_BIN")
out  = Path("$OUT_PNG")
raw = resp.read_bytes()

# PNG magic
if raw[:8] == b"\x89PNG\r\n\x1a\n":
    out.write_bytes(raw)
    print("png-bytes")
    sys.exit(0)

# Try JSON
try:
    obj = json.loads(raw.decode("utf-8", "ignore"))
except Exception as e:
    print("not-json:", e)
    sys.exit(2)

b64 = obj.get("image") or obj.get("png_b64")
if b64:
    out.write_bytes(base64.b64decode(b64))
    print("json-b64")
    sys.exit(0)

path = obj.get("path") or obj.get("file")
if path and os.path.exists(path):
    shutil.copyfile(path, out)
    print("json-path")
    sys.exit(0)

print("json-no-image-keys:", list(obj.keys())[:30])
sys.exit(3)
PY

[[ -s "$OUT_PNG" ]] && PASS "Image generated: $OUT_PNG" || FAIL "Image contract failed (no PNG output)"

STEP "4) TTS CONTRACT"
OUT_WAV="$TESTDIR/phase2_tts.wav"
curl -fsS http://localhost:8010/audio/tts \
  -H "Content-Type: application/json" \
  -d '{"text":"Phase two test successful."}' \
  -o "$OUT_WAV" || FAIL "TTS request failed"

[[ -s "$OUT_WAV" ]] && PASS "Audio generated: $OUT_WAV" || FAIL "TTS returned empty output"

STEP "5) Summary"
PASS "PHASE 2 VERIFIED (LLM + IMAGE + TTS)"
echo "Artifacts:"
ls -lh "$TESTDIR" | tail -n 20
