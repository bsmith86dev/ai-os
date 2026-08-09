#!/usr/bin/env bash
set -Eeuo pipefail

PASS(){ echo -e "✅  $1"; }
WARN(){ echo -e "⚠️  $1"; }
FAIL(){ echo -e "❌  $1"; exit 1; }
STEP(){ echo -e "\n🔹 $1"; }

trap 'FAIL "Aborted (line $LINENO). Last command: $BASH_COMMAND"' ERR

BASE="$HOME/ai-os"
ROUTER_DIR="$BASE/router"
MAIN="$ROUTER_DIR/main.py"
TESTDIR="$BASE/data/shared/tests"
mkdir -p "$TESTDIR"
cd "$BASE"

need(){ command -v "$1" >/dev/null 2>&1 || FAIL "Missing command: $1"; }
need docker
need python3
need curl

STEP "1) Verify router/main.py exists"
[[ -f "$MAIN" ]] || FAIL "Missing $MAIN"
PASS "Found $MAIN"

STEP "2) Find newest backup main.py.bak.*"
latest_bak="$(ls -1t "$ROUTER_DIR"/main.py.bak.* 2>/dev/null | head -n 1 || true)"
if [[ -z "${latest_bak:-}" ]]; then
  FAIL "No backups found at $ROUTER_DIR/main.py.bak.* (can't auto-recover)."
fi
PASS "Latest backup: $(basename "$latest_bak")"

STEP "3) Quick syntax check current main.py"
if python3 -m py_compile "$MAIN" >/dev/null 2>&1; then
  PASS "Current main.py compiles (no syntax error)"
else
  WARN "Current main.py is broken; restoring from backup"
  cp -a "$MAIN" "$MAIN.broken.$(date +%Y%m%d_%H%M%S)"
  cp -a "$latest_bak" "$MAIN"
  PASS "Restored main.py from backup"
fi

STEP "4) Confirm restored main.py compiles"
python3 -m py_compile "$MAIN"
PASS "main.py compiles"

STEP "5) Apply SAFE patch for memory_query (no parentheses surgery)"
# We patch ONLY the single line that calls qdrant.search(...) by replacing it with
# a small helper wrapper + wrapper call. No regex on whole call blocks.
python3 - <<'PY'
from pathlib import Path
import re

p = Path.home() / "ai-os" / "router" / "main.py"
s = p.read_text()

if "def memory_query" not in s:
    raise SystemExit("Could not find def memory_query in router/main.py")

# Insert helper after imports (only if missing)
if "_qdrant_query_points" not in s:
    helper = "\n\ndef _qdrant_query_points(qdrant, collection_name, vector, limit=5):\n" \
             "    # qdrant-client compatibility: prefer query_points(), fallback to search()\n" \
             "    if hasattr(qdrant, 'query_points'):\n" \
             "        res = qdrant.query_points(\n" \
             "            collection_name=collection_name,\n" \
             "            query=vector,\n" \
             "            limit=limit,\n" \
             "            with_payload=True,\n" \
             "        )\n" \
             "        pts = getattr(res, 'points', None)\n" \
             "        if pts is not None:\n" \
             "            return pts\n" \
             "        if isinstance(res, dict) and 'result' in res:\n" \
             "            return res['result']\n" \
             "        return res\n" \
             "    if hasattr(qdrant, 'search'):\n" \
             "        return qdrant.search(\n" \
             "            collection_name=collection_name,\n" \
             "            query_vector=vector,\n" \
             "            limit=limit,\n" \
             "            with_payload=True,\n" \
             "        )\n" \
             "    raise AttributeError('Qdrant client has neither query_points nor search')\n"

    m = re.search(r"(?:^from[^\n]*\n|^import[^\n]*\n)+", s, flags=re.M)
    if not m:
        raise SystemExit("Could not locate import block for insertion")
    s = s[:m.end()] + helper + s[m.end():]

# Now patch only the assignment line for hits = qdrant.search(...)
# Keep it conservative: replace the exact substring "qdrant.search" with "_qdrant_query_points"
# and adjust args afterwards if needed by looking for known param names.
if "qdrant.search(" not in s and "qdrant.search (" not in s:
    # Already patched or uses a different API
    p.write_text(s)
    print("no-qdrant-search-found")
    raise SystemExit(0)

# Replace the call target first
s2 = s.replace("qdrant.search(", "_qdrant_query_points(qdrant, collection_name, query_vec, top_k)  # patched\n    # qdrant.search(", 1)

# If we did that but didn't actually create "hits = _qdrant_query_points", inject it right after query_vec is defined.
if "hits = _qdrant_query_points" not in s2:
    lines = s2.splitlines(True)
    injected = False
    in_mem = False
    for i, line in enumerate(lines):
        if line.startswith("def memory_query"):
            in_mem = True
        if in_mem and ("query_vec" in line and "=" in line) and not injected:
            indent = re.match(r"^(\s*)", line).group(1)
            lines.insert(i+1, f"{indent}hits = _qdrant_query_points(qdrant, collection_name, query_vec, top_k)\n")
            injected = True
            break
    s2 = "".join(lines)

p.write_text(s2)
print("patched")
PY

PASS "Safe patch applied"

STEP "6) Compile-check after patch"
python3 -m py_compile "$MAIN"
PASS "main.py still compiles after patch"

STEP "7) Rebuild + restart router"
docker compose build router
docker compose up -d router
PASS "Router rebuilt + restarted"

STEP "8) Wait for router health"
for i in $(seq 1 40); do
  if curl -fsS http://localhost:8010/health >/dev/null 2>&1; then
    PASS "Router /health OK"
    break
  fi
  sleep 1
  if [[ "$i" == "40" ]]; then
    docker logs --tail=120 ai-router || true
    FAIL "Router did not become healthy"
  fi
done

STEP "9) Run memory contract test"
if [[ -x "$BASE/phase3-test-memory.sh" ]]; then
  "$BASE/phase3-test-memory.sh"
  PASS "phase3-test-memory.sh passed"
else
  WARN "phase3-test-memory.sh missing/not executable"
fi

PASS "PHASE 3 router recovered + memory query patched"
