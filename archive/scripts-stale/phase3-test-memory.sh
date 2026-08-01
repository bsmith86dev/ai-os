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
need curl
need python3

ROUTER="http://localhost:8010"

STEP "1) Router health"
curl -fsS "$ROUTER/health" >/dev/null && PASS "Router /health OK" || FAIL "Router /health failed"

STEP "2) Memory UPSERT contract (must return JSON {ok:true, id:<uuid>})"
up_hdr="$TESTDIR/phase3_memory_upsert_headers.txt"
up_body="$TESTDIR/phase3_memory_upsert_body.json"

TEXT="Phase3 memory contract $(date -u +"%Y-%m-%dT%H:%M:%SZ")"

payload="$(python3 - <<PY
import json
print(json.dumps({"text":"$TEXT","tags":["phase3","contract"],"source":"phase3-test-memory"}))
PY
)"

code="$(curl -sS --max-time 60 -D "$up_hdr" -o "$up_body" -w "%{http_code}" \
  "$ROUTER/memory/upsert" \
  -H "Content-Type: application/json" \
  -d "$payload" || true)"

if [[ "$code" != "200" ]]; then
  echo "HTTP $code"
  echo "---- headers ----"; tail -n 50 "$up_hdr" || true
  echo "---- body ----"; head -c 2000 "$up_body" || true
  FAIL "Upsert failed"
fi

# ✅ IMPORTANT: pass file path as argv[1] using python3 - "$up_body"
MEM_ID="$(python3 - "$up_body" <<'PY'
import json,sys
path = sys.argv[1]
j = json.load(open(path, "r", encoding="utf-8"))
assert j.get("ok") is True, j
assert j.get("id"), j
print(j["id"])
PY
)"

PASS "Upsert OK (id=$MEM_ID)"

STEP "3) Memory QUERY contract (must return results containing inserted text)"
q_hdr="$TESTDIR/phase3_memory_query_headers.txt"
q_body="$TESTDIR/phase3_memory_query_body.json"

q_payload="$(python3 - <<PY
import json
print(json.dumps({"query":"$TEXT","top_k":3}))
PY
)"

code="$(curl -sS --max-time 60 -D "$q_hdr" -o "$q_body" -w "%{http_code}" \
  "$ROUTER/memory/query" \
  -H "Content-Type: application/json" \
  -d "$q_payload" || true)"

if [[ "$code" != "200" ]]; then
  echo "HTTP $code"
  echo "---- headers ----"; tail -n 50 "$q_hdr" || true
  echo "---- body ----"; head -c 4000 "$q_body" || true
  FAIL "Query failed"
fi

# ✅ IMPORTANT: pass TEXT + q_body as argv
python3 - "$TEXT" "$q_body" <<'PY'
import json,sys
text = sys.argv[1].lower()
path = sys.argv[2]
j = json.load(open(path, "r", encoding="utf-8"))

results = j.get("results") or j.get("data") or j.get("matches") or []
blob = json.dumps(results).lower()

if text not in blob:
    print("Response keys:", list(j.keys()))
    print("First result sample:", results[0] if results else None)
    raise SystemExit(2)

print("found-text")
PY
PASS "Query OK (inserted text found in results)"

STEP "4) Summary"
PASS "PHASE 3 MEMORY VERIFIED end-to-end"
echo "Artifacts saved in: $TESTDIR"
echo " - $up_body"
echo " - $q_body"
