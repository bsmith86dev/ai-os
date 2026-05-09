#!/usr/bin/env bash
set -Eeuo pipefail

PASS(){ echo -e "✅  $1"; }
FAIL(){ echo -e "❌  $1"; exit 1; }
STEP(){ echo -e "\n🔹 $1"; }

trap 'FAIL "Script aborted (line $LINENO). Last command: $BASH_COMMAND"' ERR

BASE="$HOME/ai-os"
cd "$BASE"

[[ -f "$BASE/phase2-test-all.sh" ]] || FAIL "Missing $BASE/phase2-test-all.sh"

STEP "1) Patch IMAGE CONTRACT section to be file-based + status-aware"

python3 - <<'PY'
from pathlib import Path

p = Path.home() / "ai-os" / "phase2-test-all.sh"
s = p.read_text()

start = s.find('STEP "IMAGE CONTRACT"')
if start == -1:
    raise SystemExit("Could not find IMAGE CONTRACT block")

end = s.find('STEP "TTS CONTRACT"', start)
if end == -1:
    raise SystemExit("Could not find TTS CONTRACT block")

new_block = r'''STEP "IMAGE CONTRACT"
out="$TESTDIR/phase2_router_image.png"
resp_bin="$TESTDIR/phase2_router_image_response.bin"
resp_hdr="$TESTDIR/phase2_router_image_headers.txt"

code="$(curl -sS --max-time 600 \
  -D "$resp_hdr" \
  -o "$resp_bin" \
  -w "%{http_code}" \
  http://localhost:8010/image/txt2img \
  -H "Content-Type: application/json" \
  -d '{"prompt":"a cyberpunk server room glowing neon, ultra detailed, sharp focus","width":768,"height":768,"steps":20,"cfg":7.0,"ckpt_name":"v1-5-pruned-emaonly.safetensors"}' || true)"

if [[ -z "${code:-}" ]]; then
  echo "---- router call failed (no HTTP code) ----"
  tail -n 50 "$resp_hdr" 2>/dev/null || true
  ls -lh "$resp_bin" 2>/dev/null || true
  FAIL "Router call failed (no HTTP status). Check: docker logs --tail=200 ai-router"
fi

if [[ "$code" != "200" ]]; then
  echo "---- HTTP $code ----"
  echo "---- headers ----"
  tail -n 50 "$resp_hdr" || true
  echo "---- body (first 4KB) ----"
  head -c 4096 "$resp_bin" | sed 's/[^[:print:]\t]/./g' || true
  FAIL "Image endpoint returned HTTP $code. Check: docker logs --tail=200 ai-router"
fi

if [[ ! -s "$resp_bin" ]]; then
  echo "---- empty body ----"
  tail -n 50 "$resp_hdr" || true
  FAIL "Image endpoint returned HTTP 200 but empty body"
fi

python3 - <<'PY'
import json, base64, os, shutil
from pathlib import Path

testdir = Path.home() / "ai-os" / "data" / "shared" / "tests"
resp = testdir / "phase2_router_image_response.bin"
out  = testdir / "phase2_router_image.png"

raw = resp.read_bytes()

# PNG magic header
if raw[:8] == b"\x89PNG\r\n\x1a\n":
    out.write_bytes(raw)
    print("png-bytes")
    raise SystemExit(0)

# Try JSON
obj = json.loads(raw.decode("utf-8", "ignore"))

b64 = obj.get("image") or obj.get("png_b64")
if b64:
    out.write_bytes(base64.b64decode(b64))
    print("json-b64")
    raise SystemExit(0)

path = obj.get("path") or obj.get("file")
if path and os.path.exists(path):
    shutil.copyfile(path, out)
    print("json-path")
    raise SystemExit(0)

print("json-no-image-keys:", list(obj.keys())[:20])
raise SystemExit(3)
PY

[[ -s "$out" ]] && PASS "Image generated: $out" || FAIL "Image output missing/empty"
'''

patched = s[:start] + new_block + "\n\n" + s[end:]
p.write_text(patched)
print("patched:", p)
PY

PASS "phase2-test-all.sh patched"

STEP "2) Run tests again"
"$BASE/phase2-test-all.sh"
PASS "All Phase 2 tests passed"
