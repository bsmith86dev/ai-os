#!/usr/bin/env bash
set -Eeuo pipefail

PASS(){ echo -e "✅  $1"; }
WARN(){ echo -e "⚠️  $1"; }
FAIL(){ echo -e "❌  $1"; exit 1; }
STEP(){ echo -e "\n🔹 $1"; }

trap 'FAIL "Aborted (line $LINENO). Last command: $BASH_COMMAND"' ERR

BASE="$HOME/ai-os"
TESTDIR="$BASE/data/shared/tests/phase3_query_debug"
mkdir -p "$TESTDIR"
cd "$BASE"

need(){ command -v "$1" >/dev/null 2>&1 || FAIL "Missing command: $1"; }
need curl
need docker
need python3

ROUTER="http://localhost:8010"
QDRANT="http://localhost:6333"

STEP "1) Sanity: containers up"
docker ps --format '{{.Names}} {{.Status}}' | grep -E '^(ai-router|ai-qdrant) ' > "$TESTDIR/containers_status.txt" || true
cat "$TESTDIR/containers_status.txt" || true

STEP "2) Router health"
curl -fsS "$ROUTER/health" >/dev/null && PASS "Router /health OK" || FAIL "Router /health failed"

STEP "3) Qdrant health"
curl -fsS "$QDRANT/healthz" >/dev/null && PASS "Qdrant /healthz OK" || FAIL "Qdrant /healthz failed"

STEP "4) Capture router OpenAPI (routes + schemas)"
curl -fsS "$ROUTER/openapi.json" -o "$TESTDIR/router_openapi.json" && PASS "Saved router_openapi.json" || WARN "Could not fetch openapi.json"

STEP "5) Print router env (Qdrant + embeddings)"
docker exec ai-router sh -lc '
echo "QDRANT_URL=${QDRANT_URL:-}";
echo "QDRANT_HOST=${QDRANT_HOST:-}";
echo "QDRANT_PORT=${QDRANT_PORT:-}";
echo "QDRANT_COLLECTION=${QDRANT_COLLECTION:-}";
echo "EMBEDDING_MODEL=${EMBEDDING_MODEL:-}";
python -V
' | tee "$TESTDIR/router_env.txt" >/dev/null || WARN "Could not read router env"

STEP "6) List qdrant collections (host)"
curl -fsS "$QDRANT/collections" -o "$TESTDIR/qdrant_collections.json" \
  && PASS "Saved qdrant_collections.json" || WARN "Could not list qdrant collections"

STEP "7) Run MEMORY QUERY (capture code/headers/body)"
hdr="$TESTDIR/memory_query_headers.txt"
body="$TESTDIR/memory_query_body.bin"

# Use a unique query; if your router ignores it, that's fine—we just want the traceback.
QUERY="phase3-debug-query $(date -u +"%Y-%m-%dT%H:%M:%SZ")"

payload="$(python3 - <<PY
import json
print(json.dumps({"query":"$QUERY","top_k":3}))
PY
)"

code="$(curl -sS --max-time 60 \
  -D "$hdr" -o "$body" -w "%{http_code}" \
  "$ROUTER/memory/query" \
  -H "Content-Type: application/json" \
  -d "$payload" || true)"

echo "HTTP_CODE=$code" | tee "$TESTDIR/memory_query_http_code.txt" >/dev/null

echo "---- last 30 header lines ----"
tail -n 30 "$hdr" || true

echo "---- first 2KB body printable ----"
head -c 2048 "$body" | sed 's/[^[:print:]\t ]/./g' || true

if [[ "$code" != "200" ]]; then
  WARN "Query returned HTTP $code (expected 200). Collecting logs..."

  docker logs --tail=400 ai-router > "$TESTDIR/ai-router_tail400.log" 2>&1 || true
  docker logs --tail=200 ai-qdrant > "$TESTDIR/ai-qdrant_tail200.log" 2>&1 || true

  echo
  echo "✅  Debug bundle saved in: $TESTDIR"
  echo "📌 Paste this next:"
  echo "---- ai-router_tail400.log (last ~120 lines) ----"
  tail -n 120 "$TESTDIR/ai-router_tail400.log" || true
  echo "---- qdrant_collections.json ----"
  cat "$TESTDIR/qdrant_collections.json" 2>/dev/null || true

  FAIL "Memory query failed (HTTP $code). See $TESTDIR/ai-router_tail400.log for traceback."
fi

PASS "Memory query returned 200 OK"
PASS "Debug bundle saved in: $TESTDIR"
