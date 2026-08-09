#!/usr/bin/env bash
set -Eeuo pipefail

PASS(){ echo -e "✅  $1"; }
WARN(){ echo -e "⚠️  $1"; }
FAIL(){ echo -e "❌  $1"; exit 1; }
STEP(){ echo -e "\n🔹 $1"; }

trap 'FAIL "Aborted (line $LINENO). Last command: $BASH_COMMAND"' ERR

BASE="$HOME/ai-os"
cd "$BASE"

need(){ command -v "$1" >/dev/null 2>&1 || FAIL "Missing command: $1"; }
need docker
need curl
need python3

STEP "1) Quick container status"
docker compose ps | sed -n '1,160p' || true

STEP "2) Check router container health / restart loop + logs"
if docker ps --format '{{.Names}}' | grep -qx 'ai-router'; then
  PASS "ai-router exists"
else
  FAIL "ai-router not running at all"
fi

echo "---- last 120 lines of ai-router logs ----"
docker logs --tail=120 ai-router || true

# If it's restarting, show it
RESTARTS="$(docker inspect -f '{{.RestartCount}}' ai-router 2>/dev/null || echo 0)"
echo "router RestartCount=$RESTARTS"
if [[ "${RESTARTS:-0}" -gt 0 ]]; then
  WARN "Router has restarted (crash-loop likely)"
fi

STEP "3) Patch router Dockerfile to include runtime libs (libgomp1, libstdc++6)"
[[ -f "$BASE/router/Dockerfile" ]] || FAIL "Missing $BASE/router/Dockerfile"

python3 - <<'PY'
from pathlib import Path
p = Path.home()/ "ai-os"/"router"/"Dockerfile"
s = p.read_text()

# Replace the apt-get line with one that includes libgomp1 and libstdc++6
# We keep it deterministic: if already present, do nothing.
if "libgomp1" in s:
    print("Dockerfile already includes libgomp1")
    raise SystemExit(0)

import re
def repl(m):
    # preserve structure but add packages
    return ("RUN apt-get update && apt-get install -y --no-install-recommends "
            "ca-certificates curl libgomp1 libstdc++6 && rm -rf /var/lib/apt/lists/*")

s2, n = re.subn(r'^RUN apt-get update.*rm -rf /var/lib/apt/lists/\*.*$', repl, s, flags=re.M)
if n == 0:
    # If the line is different, just insert a new RUN after WORKDIR
    lines = s.splitlines()
    out=[]
    inserted=False
    for ln in lines:
        out.append(ln)
        if (not inserted) and ln.strip().startswith("WORKDIR"):
            out.append('RUN apt-get update && apt-get install -y --no-install-recommends ca-certificates curl libgomp1 libstdc++6 && rm -rf /var/lib/apt/lists/*')
            inserted=True
    s2="\n".join(out)+"\n"
p.write_text(s2)
print("Dockerfile patched")
PY
PASS "Dockerfile patched"

STEP "4) Rebuild baked router image"
docker build -t ai-os-router:phase3 "$BASE/router" >/dev/null
PASS "Rebuilt ai-os-router:phase3"

STEP "5) Recreate router cleanly"
docker compose up -d --force-recreate router >/dev/null
PASS "Router recreated"

STEP "6) Verify router is responding (retry loop)"
ok=0
for i in {1..30}; do
  if curl -fsS http://localhost:8010/health >/dev/null 2>&1; then
    ok=1
    break
  fi
  sleep 1
done

if [[ "$ok" -eq 1 ]]; then
  PASS "Router /health OK"
else
  echo "---- last 200 lines of ai-router logs ----"
  docker logs --tail=200 ai-router || true
  FAIL "Router still not healthy after rebuild"
fi

STEP "7) Quick memory smoke test (optional but recommended)"
resp="$(curl -fsS http://localhost:8010/memory/upsert \
  -H "Content-Type: application/json" \
  -d '{"text":"Phase3 memory smoke test entry","tags":["phase3"],"source":"health-fix"}')"
echo "$resp" | python3 - <<'PY'
import json,sys
j=json.load(sys.stdin)
assert j.get("ok") is True
assert j.get("id")
print("ok")
PY
PASS "Memory upsert OK"

PASS "PHASE 3 ROUTER HEALTH FIX COMPLETE"
