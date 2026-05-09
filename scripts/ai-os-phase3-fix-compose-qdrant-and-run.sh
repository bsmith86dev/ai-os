#!/usr/bin/env bash
set -Eeuo pipefail

PASS(){ echo -e "✅  $1"; }
WARN(){ echo -e "⚠️  $1"; }
FAIL(){ echo -e "❌  $1"; exit 1; }
STEP(){ echo -e "\n🔹 $1"; }

trap 'FAIL "Script aborted (line $LINENO). Last command: $BASH_COMMAND"' ERR

BASE="$HOME/ai-os"
cd "$BASE"

COMPOSE="$BASE/docker-compose.yml"
TESTDIR="$BASE/data/shared/tests"
mkdir -p "$TESTDIR"

need_cmd(){ command -v "$1" >/dev/null 2>&1 || FAIL "Missing command: $1"; }

STEP "0) Prereqs"
need_cmd docker
need_cmd curl
need_cmd python3
PASS "Runtime prerequisites OK"

[[ -f "$COMPOSE" ]] || FAIL "Missing $COMPOSE"

STEP "1) Show compose services currently defined"
docker compose config --services | tee "$TESTDIR/phase3_compose_services.txt" >/dev/null || FAIL "docker compose config failed"
echo "Services:"
cat "$TESTDIR/phase3_compose_services.txt"

if grep -qx "qdrant" "$TESTDIR/phase3_compose_services.txt"; then
  PASS "qdrant service exists in compose"
else
  WARN "qdrant service is NOT defined in compose -> injecting it now"

  cp -a "$COMPOSE" "$COMPOSE.bak.$(date +%Y%m%d_%H%M%S)"
  PASS "Backed up docker-compose.yml"

  python3 - <<'PY'
from pathlib import Path
import re, sys

p = Path.home()/"ai-os"/"docker-compose.yml"
s = p.read_text()

if "services:" not in s:
    print("ERROR: docker-compose.yml missing 'services:' root key")
    sys.exit(1)

# If qdrant is missing, add a canonical qdrant service under services:
qdrant_block = """
  qdrant:
    image: qdrant/qdrant:latest
    container_name: ai-qdrant
    restart: unless-stopped
    ports:
      - "6333:6333"
    volumes:
      - ./data/qdrant:/qdrant/storage
"""

# Insert right after "services:" line (top of services list)
m = re.search(r"^services:\s*$", s, re.M)
if not m:
    print("ERROR: could not locate 'services:' line")
    sys.exit(1)

insert_at = m.end()
s2 = s[:insert_at] + "\n" + qdrant_block + s[insert_at:]

p.write_text(s2)
print("Injected qdrant service")
PY

  PASS "qdrant injected into docker-compose.yml"
fi

STEP "2) Re-check services"
docker compose config --services | tee "$TESTDIR/phase3_compose_services_after.txt" >/dev/null
grep -qx "qdrant" "$TESTDIR/phase3_compose_services_after.txt" || FAIL "qdrant still not present after injection"
PASS "qdrant present after patch"

STEP "3) Ensure router has Qdrant env + depends_on"
cp -a "$COMPOSE" "$COMPOSE.bak.routerpatch.$(date +%Y%m%d_%H%M%S)"
python3 - <<'PY'
from pathlib import Path
import re

p = Path.home()/"ai-os"/"docker-compose.yml"
s = p.read_text()

# find router block
m = re.search(r"\n  router:\n(?:[^\n]*\n)*?(?=\n  [a-zA-Z0-9_-]+:|\nnetworks:|\Z)", s, re.M)
if not m:
    raise SystemExit("Could not find router service block")

block = s[m.start():m.end()]

# Ensure depends_on has qdrant
if "depends_on:" in block:
    if re.search(r"depends_on:\n(?:\s+- .+\n)*\s+- qdrant\n", block) is None:
        # insert "- qdrant" under depends_on
        block = re.sub(r"(depends_on:\n(?:\s+- .+\n)*)", r"\1      - qdrant\n", block)
else:
    # add depends_on if missing
    block += "\n    depends_on:\n      - qdrant\n"

# Ensure env vars exist
def ensure_env(line: str):
    nonlocal_block = block
    if line in nonlocal_block:
        return nonlocal_block
    # insert under environment:
    if "environment:" in nonlocal_block:
        nonlocal_block = re.sub(r"(environment:\n)", r"\1      - " + line + "\n", nonlocal_block, count=1)
    else:
        # add environment section
        nonlocal_block += "\n    environment:\n      - " + line + "\n"
    return nonlocal_block

# We will add these if missing
for env in [
    "QDRANT_HOST=qdrant",
    "QDRANT_PORT=6333",
    "QDRANT_COLLECTION=memories",
]:
    # Store with exact compose format "- KEY=VALUE" (script uses later too)
    block = ensure_env(env)

# Replace in file
s2 = s[:m.start()] + block + s[m.end():]
p.write_text(s2)
print("Router patched for qdrant env + depends_on")
PY

PASS "Router patched for qdrant"

STEP "4) Bring up qdrant + router (and keep your existing stack intact)"
docker compose up -d qdrant >/dev/null
PASS "qdrant started"

docker compose up -d --no-deps --force-recreate router >/dev/null
PASS "router recreated"

STEP "5) Health checks"
curl -fsS http://localhost:6333/healthz >/dev/null && PASS "Qdrant healthy" || FAIL "Qdrant not healthy"
curl -fsS http://localhost:8010/health >/dev/null && PASS "Router healthy" || FAIL "Router not healthy"

STEP "6) Phase 3 memory smoke test (upsert + search)"
curl -fsS http://localhost:8010/memory/health | tee "$TESTDIR/phase3_memory_health.json" >/dev/null || FAIL "Router memory health missing (router not running Phase3 code?)"
PASS "Router /memory/health reachable"

curl -fsS http://localhost:8010/memory/upsert \
  -H "Content-Type: application/json" \
  -d '{
    "items": [
      {"text":"AI-OS uses vLLM + ComfyUI + Piper and is orchestrated by a FastAPI router.", "meta":{"type":"profile","source":"phase3"}},
      {"text":"User preference: scripts first, then explanation. Always show PASS/FAIL.", "meta":{"type":"preference","source":"phase3"}}
    ]
  }' | tee "$TESTDIR/phase3_memory_upsert.json" >/dev/null || FAIL "Memory upsert failed"
PASS "Memory upsert OK"

curl -fsS http://localhost:8010/memory/search \
  -H "Content-Type: application/json" \
  -d '{"query":"What format do I prefer from you?","top_k":5}' \
  | tee "$TESTDIR/phase3_memory_search.json" >/dev/null || FAIL "Memory search failed"

python3 - <<'PY'
import json, pathlib
p = pathlib.Path.home()/"ai-os"/"data"/"shared"/"tests"/"phase3_memory_search.json"
obj = json.loads(p.read_text())
matches = obj.get("matches", [])
if not matches:
    raise SystemExit("No matches returned")
top = (matches[0].get("text") or "").lower()
if "scripts" not in top and "pass/fail" not in top:
    print("Top match:", matches[0].get("text","")[:120])
    raise SystemExit("Search returned matches but top result doesn't look like our inserted memory")
print("OK:", len(matches), "matches")
PY

PASS "Phase 3 memory search validated"

STEP "7) Done"
PASS "Phase 3 compose + qdrant foundation is fixed and verified"
echo "Artifacts: $TESTDIR"
