#!/usr/bin/env bash
set -Eeuo pipefail

PASS(){ echo -e "✅  $1"; }
FAIL(){ echo -e "❌  $1"; exit 1; }
STEP(){ echo -e "\n🔹 $1"; }

ROUTER="${ROUTER:-http://localhost:8010}"
TIMEOUT="${TIMEOUT:-60}"

STEP "Waiting for router readiness: $ROUTER/health (timeout=${TIMEOUT}s)"

end=$((SECONDS + TIMEOUT))
last=""

while (( SECONDS < end )); do
  # capture both body and code
  resp="$(curl -sS --max-time 2 -w '\n%{http_code}' "$ROUTER/health" 2>/dev/null || true)"
  code="$(printf '%s' "$resp" | tail -n1 || true)"
  body="$(printf '%s' "$resp" | sed '$d' || true)"

  if [[ "$code" == "200" ]]; then
    PASS "Router is healthy"
    echo "$body"
    exit 0
  fi

  last="$code"
  sleep 1
done

FAIL "Router not healthy within ${TIMEOUT}s (last HTTP code: ${last:-none}). Check: docker logs --tail=200 ai-router"
