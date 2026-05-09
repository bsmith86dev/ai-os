#!/usr/bin/env bash
set -Eeuo pipefail

PASS(){ echo -e "✅  $1"; }
FAIL(){ echo -e "❌  $1"; exit 1; }
STEP(){ echo -e "\n🔹 $1"; }

trap 'FAIL "Aborted (line $LINENO). Last command: $BASH_COMMAND"' ERR

BASE="$HOME/ai-os"
cd "$BASE"

ROUTER_PY="$BASE/router/main.py"
COMPOSE="$BASE/docker-compose.yml"

[[ -f "$ROUTER_PY" ]] || FAIL "Missing $ROUTER_PY"
[[ -f "$COMPOSE" ]] || FAIL "Missing $COMPOSE"

ts="$(date +%Y%m%d_%H%M%S)"
cp -a "$ROUTER_PY" "$ROUTER_PY.bak.$ts"
PASS "Backed up router/main.py -> main.py.bak.$ts"

STEP "1) Patch router/main.py defaults + memory_used reporting"
python3 - <<'PY'
from pathlib import Path
import re

p = Path.home() / "ai-os" / "router" / "main.py"
s = p.read_text()

# 1) safer default collection name
s2 = re.sub(
    r'QDRANT_COLLECTION\s*=\s*os\.getenv\("QDRANT_COLLECTION",\s*"[^"]*"\)',
    'QDRANT_COLLECTION = os.getenv("QDRANT_COLLECTION", "memories_384")',
    s
)

# 2) memory_used reflects actual usage
# Replace: memory_used=bool(inp.use_memory)
s3 = s2.replace("memory_used=bool(inp.use_memory)", "memory_used=bool(mem_text)")

p.write_text(s3)
print("patched")
PY
PASS "router/main.py patched"

STEP "2) Host compile-check"
rm -rf "$BASE/router/__pycache__" || true
python3 -m py_compile "$ROUTER_PY"
PASS "router/main.py compiles"

STEP "3) Ensure docker-compose router env is consistent (QDRANT_COLLECTION + EMBEDDING_DIM)"
python3 - <<'PY'
from pathlib import Path
import re

p = Path.home() / "ai-os" / "docker-compose.yml"
s = p.read_text().splitlines()

out=[]
in_router=False
indent_router=None
env_block=False

def leading_spaces(line): return len(line) - len(line.lstrip(' '))

# very light-touch: only ensures the two env lines exist under router.environment
for i,line in enumerate(s):
    if re.match(r'^\s*router:\s*$', line):
        in_router=True
        indent_router=leading_spaces(line)
        env_block=False
        out.append(line); continue

    if in_router:
        # left router block when indentation decreases to router indent or less (and non-empty)
        if line.strip() and leading_spaces(line) <= indent_router:
            # leaving router block
            in_router=False
            env_block=False

    out.append(line)

txt="\n".join(out)

# Ensure router has environment section; if missing, add a minimal one after ports mapping
# This is best-effort; if your compose already has env, we just ensure the two entries exist.
lines = txt.splitlines()
result=[]
in_router=False
indent_router=0
saw_env=False
env_indent=None
env_items=set()

for idx,line in enumerate(lines):
    if re.match(r'^\s*router:\s*$', line):
        in_router=True
        indent_router=leading_spaces(line)
        saw_env=False
        env_indent=None
        env_items=set()
        result.append(line)
        continue

    if in_router:
        if line.strip() and leading_spaces(line) <= indent_router:
            # leaving router block: if env existed, ensure required lines are present
            if saw_env and env_indent is not None:
                needed = {
                    f'{" "*(env_indent+2)}- QDRANT_COLLECTION=memories_384',
                    f'{" "*(env_indent+2)}- EMBEDDING_DIM=384',
                }
                missing = [x for x in needed if x not in env_items]
                if missing:
                    # insert missing just before leaving router (right before current line)
                    for m in missing:
                        result.append(m)
            in_router=False

    if in_router:
        # detect environment:
        if re.match(r'^\s*environment:\s*$', line):
            saw_env=True
            env_indent=leading_spaces(line)
            result.append(line)
            continue
        if saw_env and env_indent is not None:
            # env items are "- KEY=VALUE"
            if re.match(r'^\s*-\s+\w+=', line) and leading_spaces(line) >= env_indent+2:
                env_items.add(line)
                result.append(line)
                continue
            # if we hit a line that is not an env item and indentation <= env_indent, env block ended
            if line.strip() and leading_spaces(line) <= env_indent:
                needed = {
                    f'{" "*(env_indent+2)}- QDRANT_COLLECTION=memories_384',
                    f'{" "*(env_indent+2)}- EMBEDDING_DIM=384',
                }
                missing = [x for x in needed if x not in env_items]
                for m in missing:
                    result.append(m)
                saw_env=False
                env_indent=None
                env_items=set()
                result.append(line)
                continue

    result.append(line)

Path.home().joinpath("ai-os","docker-compose.yml").write_text("\n".join(result) + "\n")
print("compose patched (best-effort)")
PY
PASS "compose env ensured"

STEP "4) Rebuild + restart router"
docker compose build --no-cache router
docker compose up -d --force-recreate router
PASS "router rebuilt + restarted"

STEP "5) Smoke tests"
curl -fsS http://localhost:8010/health | python3 -m json.tool >/dev/null
PASS "/health OK"

# memory upsert
UP=$(curl -fsS http://localhost:8010/memory/upsert -H "Content-Type: application/json" \
  -d '{"text":"phase4 chat smoke memory","tags":["phase4"],"source":"phase4-script"}')
echo "$UP" | python3 -m json.tool >/dev/null
PASS "/memory/upsert OK"

# memory query
curl -fsS http://localhost:8010/memory/query -H "Content-Type: application/json" \
  -d '{"query":"phase4 chat smoke memory","top_k":3}' | python3 -m json.tool >/dev/null
PASS "/memory/query OK"

# chat
curl -fsS http://localhost:8010/chat -H "Content-Type: application/json" \
  -d '{"message":"Say hello in 1 sentence and include the word router.","use_memory":true}' \
  | python3 -m json.tool >/dev/null
PASS "/chat OK"

echo -e "\n✅ Phase 4 router patch + rebuild complete."
