#!/usr/bin/env bash
set -Eeuo pipefail

PASS(){ echo -e "✅  $1"; }
WARN(){ echo -e "⚠️  $1"; }
FAIL(){ echo -e "❌  $1"; exit 1; }
STEP(){ echo -e "\n🔹 $1"; }

trap 'FAIL "Aborted (line $LINENO). Last command: $BASH_COMMAND"' ERR

BASE="$HOME/ai-os"
TESTDIR="$BASE/data/shared/tests"
mkdir -p "$TESTDIR"
cd "$BASE"

need(){ command -v "$1" >/dev/null 2>&1 || FAIL "Missing command: $1"; }
need docker
need curl
need python3

ROUTER="http://localhost:8010"
QDRANT="http://localhost:6333"

STEP "1) Verify services are up"
docker compose ps | sed -n '1,160p' || true

STEP "2) Router health"
curl -fsS "$ROUTER/health" >/dev/null && PASS "Router /health OK" || FAIL "Router /health failed"

STEP "3) Qdrant health (host -> qdrant)"
code="$(curl -sS -o "$TESTDIR/qdrant_health.json" -w "%{http_code}" "$QDRANT/healthz" || true)"
if [[ "$code" == "200" ]]; then
  PASS "Qdrant /healthz OK"
else
  echo "HTTP $code"
  head -c 2000 "$TESTDIR/qdrant_health.json" || true
  FAIL "Qdrant not healthy/reachable on :6333"
fi

STEP "4) Confirm router actually exposes memory endpoints (OpenAPI)"
code="$(curl -sS -o "$TESTDIR/router_openapi.json" -w "%{http_code}" "$ROUTER/openapi.json" || true)"
if [[ "$code" != "200" ]]; then
  echo "HTTP $code"
  head -c 2000 "$TESTDIR/router_openapi.json" || true
  FAIL "Router OpenAPI not reachable. That usually means the router isn't running the expected app."
fi
PASS "Fetched /openapi.json"

echo "Memory-like routes found:"
python3 - <<'PY'
import json
from pathlib import Path
p = Path.home()/ "ai-os"/"data"/"shared"/"tests"/"router_openapi.json"
j = json.loads(p.read_text())
paths = j.get("paths", {})
mem = [k for k in paths.keys() if "memory" in k.lower()]
for k in sorted(mem):
    print(" -", k, "=>", ", ".join(sorted(paths[k].keys())))
if not mem:
    print(" (none found)")
PY

STEP "5) Try calling /memory/upsert (capture status + body safely)"
hdr="$TESTDIR/memory_upsert_headers.txt"
body="$TESTDIR/memory_upsert_body.bin"
code="$(curl -sS --max-time 60 -D "$hdr" -o "$body" -w "%{http_code}" \
  "$ROUTER/memory/upsert" \
  -H "Content-Type: application/json" \
  -d '{"text":"Phase3 memory smoke test entry","tags":["phase3"],"source":"debug-script"}' || true)"

echo "HTTP $code"
echo "---- headers (last 30 lines) ----"
tail -n 30 "$hdr" || true
echo "---- body (first 2KB printable) ----"
head -c 2048 "$body" | sed 's/[^[:print:]\t ]/./g' || true
echo

if [[ "$code" != "200" ]]; then
  WARN "/memory/upsert did not return 200. Likely endpoint path differs or router expects different payload."
fi

STEP "6) If /memory/upsert didn't return JSON, auto-try other memory endpoints discovered in OpenAPI"
python3 - <<'PY'
import json, subprocess, shlex
from pathlib import Path

router = "http://localhost:8010"
testdir = Path.home()/ "ai-os"/"data"/"shared"/"tests"
openapi = json.loads((testdir/"router_openapi.json").read_text())
paths = openapi.get("paths", {})

# candidate POST endpoints containing "memory"
candidates = []
for path, methods in paths.items():
    if "memory" in path.lower() and "post" in methods:
        candidates.append(path)

payload = '{"text":"Phase3 memory smoke test entry","tags":["phase3"],"source":"openapi-probe"}'

def call(path):
    hdr = testdir / f"probe_{path.strip('/').replace('/','_')}_headers.txt"
    body = testdir / f"probe_{path.strip('/').replace('/','_')}_body.bin"
    cmd = f"curl -sS --max-time 60 -D {shlex.quote(str(hdr))} -o {shlex.quote(str(body))} -w %{{http_code}} {shlex.quote(router+path)} -H Content-Type:application/json -d {shlex.quote(payload)}"
    code = subprocess.check_output(cmd, shell=True, text=True).strip()
    return code, hdr, body

print("Candidates:", candidates or "(none)")
for path in candidates:
    code, hdr, body = call(path)
    raw = body.read_bytes()
    print(f"\n== POST {path} -> HTTP {code} ==")
    print("body first 200 chars:", raw[:200].decode("utf-8","ignore").replace("\n"," ")[:200])
    if code == "200":
        # try parse json
        try:
            j = json.loads(raw.decode("utf-8","ignore"))
            ok = j.get("ok", None)
            has_id = ("id" in j)
            print("json parsed: ok=", ok, "has_id=", has_id, "keys=", list(j.keys())[:10])
            if ok is True and has_id:
                print("\nSUCCESS_ENDPOINT:", path)
                raise SystemExit(0)
        except Exception as e:
            print("json parse failed:", e)

print("\nNo endpoint returned {ok:true, id:...}. Check router implementation or expected schema.")
raise SystemExit(2)
PY || WARN "Auto-probe didn't find a successful memory POST endpoint."

STEP "7) Show router env (sanity: QDRANT_URL etc.)"
docker exec ai-router sh -lc 'echo "QDRANT_URL=$QDRANT_URL"; echo "QDRANT_HOST=$QDRANT_HOST"; echo "QDRANT_PORT=$QDRANT_PORT"; echo "EMBEDDING_MODEL=$EMBEDDING_MODEL"; python -V' || true
PASS "Debug artifacts saved in $TESTDIR"

PASS "MEMORY DEBUG COMPLETE"
