#!/usr/bin/env bash
set -Eeuo pipefail

PASS(){ echo -e "✅  $1"; }
WARN(){ echo -e "⚠️  $1"; }
FAIL(){ echo -e "❌  $1"; exit 1; }
STEP(){ echo -e "\n🔹 $1"; }

trap 'FAIL "Aborted (line $LINENO). Last command: $BASH_COMMAND"' ERR

BASE="$HOME/ai-os"
ROUTER_DIR="$BASE/router"
TESTDIR="$BASE/data/shared/tests"
mkdir -p "$TESTDIR"
cd "$BASE"

need(){ command -v "$1" >/dev/null 2>&1 || FAIL "Missing command: $1"; }
need docker
need curl
need python3

STEP "1) Sanity: router source exists"
[[ -f "$ROUTER_DIR/main.py" ]] || FAIL "Missing $ROUTER_DIR/main.py"
PASS "router/main.py present"

STEP "2) Backup router/main.py"
cp -a "$ROUTER_DIR/main.py" "$ROUTER_DIR/main.py.bak.$(date +%Y%m%d_%H%M%S)"
PASS "Backed up router/main.py"

STEP "3) Patch router/main.py to use qdrant query_points() with fallback"
python3 - <<'PY'
from pathlib import Path
import re

p = Path.home() / "ai-os" / "router" / "main.py"
s = p.read_text()

if "def memory_query" not in s:
    raise SystemExit("Could not find def memory_query in router/main.py")

helper = """
def _qdrant_query_points(qdrant, collection_name, vector, limit=5):
    # Compatibility wrapper across qdrant-client versions.
    # Prefer query_points(); fall back to search() if present.

    if hasattr(qdrant, "query_points"):
        res = qdrant.query_points(
            collection_name=collection_name,
            query=vector,
            limit=limit,
            with_payload=True,
        )
        points = getattr(res, "points", None)
        if points is not None:
            return points
        if isinstance(res, dict) and "result" in res:
            return res["result"]
        return res

    if hasattr(qdrant, "search"):
        return qdrant.search(
            collection_name=collection_name,
            query_vector=vector,
            limit=limit,
            with_payload=True,
        )

    raise AttributeError("Qdrant client has neither query_points nor search")
""".strip("\n")

# Insert helper after imports if missing
if "_qdrant_query_points" not in s:
    m = re.search(r"(?:^from[^\n]*\n|^import[^\n]*\n)+", s, flags=re.M)
    if not m:
        raise SystemExit("Could not find import block to insert helper after")
    insert_at = m.end()
    s = s[:insert_at] + "\n\n" + helper + "\n\n" + s[insert_at:]

# Patch the memory_query implementation:
# Replace any direct qdrant.search(...) usage with our wrapper.
# We don't try to be clever about exact argument list; we patch by pattern:
#   hits = qdrant.search( ... )
# becomes
#   hits = _qdrant_query_points(qdrant, collection_name, query_vec, top_k)
s = re.sub(
    r"hits\s*=\s*qdrant\.search\s*\([^)]*\)\s*",
    "hits = _qdrant_query_points(qdrant, collection_name, query_vec, top_k)\n",
    s,
    flags=re.S
)

# If it still contains qdrant.search( somewhere else, hard replace to avoid runtime crash.
if "qdrant.search(" in s and "hits = _qdrant_query_points" not in s:
    # best effort: find memory_query block and inject hits assignment after query_vec assignment
    lines = s.splitlines(True)
    in_mem = False
    for i, line in enumerate(lines):
        if line.startswith("def memory_query"):
            in_mem = True
        if in_mem and ("query_vec" in line and "=" in line):
            indent = re.match(r"^(\s*)", line).group(1)
            inject = f"{indent}hits = _qdrant_query_points(qdrant, collection_name, query_vec, top_k)\n"
            # only inject once
            if "hits = _qdrant_query_points" not in "".join(lines):
                lines.insert(i+1, inject)
            break
    s = "".join(lines)

p.write_text(s)
print("patched")
PY
PASS "router/main.py patched"

STEP "4) Rebuild router image + restart router"
docker compose build router
docker compose up -d router
PASS "Router rebuilt + restarted"

STEP "5) Wait for router health"
for i in $(seq 1 30); do
  if curl -fsS http://localhost:8010/health >/dev/null 2>&1; then
    PASS "Router /health OK"
    break
  fi
  sleep 1
  if [[ "$i" == "30" ]]; then
    docker logs --tail=200 ai-router || true
    FAIL "Router did not become healthy"
  fi
done

STEP "6) Re-run memory contract test"
if [[ -x "$BASE/phase3-test-memory.sh" ]]; then
  "$BASE/phase3-test-memory.sh"
  PASS "phase3-test-memory.sh completed"
else
  WARN "phase3-test-memory.sh not executable; running minimal smoke"

  curl -fsS http://localhost:8010/memory/upsert \
    -H "Content-Type: application/json" \
    -d '{"text":"phase3 fix smoke entry","tags":["phase3"],"source":"fix-script"}' \
    | tee "$TESTDIR/phase3_upsert_after_fix.json" >/dev/null

  curl -fsS http://localhost:8010/memory/query \
    -H "Content-Type: application/json" \
    -d '{"query":"phase3 fix smoke","top_k":3}' \
    | tee "$TESTDIR/phase3_query_after_fix.json" >/dev/null

  PASS "Smoke outputs saved in $TESTDIR"
fi

PASS "PHASE 3 memory query fix applied"
