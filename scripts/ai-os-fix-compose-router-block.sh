#!/usr/bin/env bash
set -Eeuo pipefail
PASS(){ echo -e "✅  $1"; }
FAIL(){ echo -e "❌  $1"; exit 1; }
STEP(){ echo -e "\n🔹 $1"; }
trap 'FAIL "Aborted (line $LINENO). Last command: $BASH_COMMAND"' ERR

BASE="$HOME/ai-os"
COMPOSE="$BASE/docker-compose.yml"
cd "$BASE"
[[ -f "$COMPOSE" ]] || FAIL "Missing $COMPOSE"

STEP "0) Backup compose"
ts="$(date +%Y%m%d_%H%M%S)"
cp -a "$COMPOSE" "$COMPOSE.bak.$ts"
PASS "Backed up -> docker-compose.yml.bak.$ts"

STEP "1) Replace router service block with a clean mapping"
python3 - <<'PY'
from pathlib import Path
import re

p = Path.home() / "ai-os" / "docker-compose.yml"
s = p.read_text()

# We only handle the common compose layout:
# services:
#   <svc>:
#   router:
#     ...
#
# We'll replace the router block at indent=2 spaces.
router_re = re.compile(
    r"(?ms)^([ \t]*services:\s*\n)(.*?)(^[ \t]{2}router:\s*\n.*?)(?=^[ \t]{2}[A-Za-z0-9_-]+:\s*\n|\Z)"
)

m = router_re.search(s)
if not m:
    # If router isn't found as a block, try to inject it right after services:
    svc_re = re.compile(r"(?m)^([ \t]*services:\s*)$")
    m2 = svc_re.search(s)
    if not m2:
        raise SystemExit("Could not find 'services:' in docker-compose.yml")
    insert_at = m2.end()
    # Insert router block right after services:
    before = s[:insert_at] + "\n"
    after = s[insert_at:] if s[insert_at:].startswith("\n") else "\n" + s[insert_at:]
    s = before + after
    # Re-run search after injection
    m = router_re.search(s)
    if not m:
        raise SystemExit("Could not locate/inject router block safely. Compose may be heavily corrupted.")

services_hdr = m.group(1)
services_body_before_router = m.group(2)

# Replace router block with known-good mapping (2-space indent)
router_block = """  router:
    build:
      context: ./router
      dockerfile: Dockerfile
    image: ai-os-router:phase4
    container_name: ai-router
    ports:
      - "8010:8010"
    environment:
      - QDRANT_URL=http://qdrant:6333
      - QDRANT_COLLECTION=memories
      - EMBEDDING_DIM=384
      - VLLM_URL=http://vllm:8000
    depends_on:
      - qdrant
      - vllm
    restart: unless-stopped
"""

# Now rebuild compose content:
# keep: services: header + everything before router within services
# replace: router block
# keep: everything after router block (captured by lookahead via slicing)
start_router = m.start(3)
end_router = m.end(3)

new = s[:start_router] + router_block + s[end_router:]
p.write_text(new)
print("router block replaced")
PY

PASS "Router block replaced"

STEP "2) Validate compose file"
docker compose config > /dev/null
PASS "docker compose config OK"

STEP "3) Show router service (rendered)"
docker compose config | sed -n '/^[[:space:]]*router:/,/^[A-Za-z0-9_-]\+:/p' | sed -n '1,220p'
PASS "Router section printed"
PYTHONWARNINGS=ignore python3 -V >/dev/null 2>&1 || true

PASS "COMPOSE ROUTER FIX COMPLETE"
