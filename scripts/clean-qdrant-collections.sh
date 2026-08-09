#!/usr/bin/env bash
set -Eeuo pipefail

PASS(){ echo -e "✅  $1"; }
WARN(){ echo -e "⚠️  $1"; }
FAIL(){ echo -e "❌  $1"; exit 1; }
STEP(){ echo -e "\n🔹 $1"; }

trap 'FAIL "Aborted (line $LINENO). Last: $BASH_COMMAND"' ERR

QDRANT="http://localhost:6333"
KEEP="${1:-memories_384}"

need(){ command -v "$1" >/dev/null 2>&1 || FAIL "Missing: $1"; }
need curl
need python3

TMP_DIR="${HOME}/ai-os/data/shared/tests"
mkdir -p "$TMP_DIR"
COLS_JSON="$TMP_DIR/qdrant_collections.json"

py_list_cols='
import json,sys
j=json.load(open(sys.argv[1],"r"))
cols=[c["name"] for c in j.get("result",{}).get("collections",[])]
print(cols)
'

py_has_col='
import json,sys
p,name=sys.argv[1],sys.argv[2]
j=json.load(open(p,"r"))
cols=[c["name"] for c in j.get("result",{}).get("collections",[])]
print("YES" if name in cols else "NO")
'

STEP "1) List current collections"
curl -fsS "$QDRANT/collections" -o "$COLS_JSON"
python3 -m json.tool < "$COLS_JSON" >/dev/null
python3 -c "$py_list_cols" "$COLS_JSON" | sed 's/^/collections: /'
PASS "Collections fetched -> $COLS_JSON"

STEP "2) Snapshot KEEP collection (if it exists): $KEEP"
if [[ "$(python3 -c "$py_has_col" "$COLS_JSON" "$KEEP")" == "YES" ]]; then
  curl -fsS -X POST "$QDRANT/collections/$KEEP/snapshots" | python3 -m json.tool >/dev/null || true
  PASS "Snapshot requested for $KEEP"
else
  WARN "Keep collection '$KEEP' not found; skipping snapshot"
fi

STEP "3) Delete old collections if present (NOT deleting: $KEEP)"
for c in memories aios_memory; do
  if [[ "$c" == "$KEEP" ]]; then
    WARN "Skipping deletion of KEEP ($KEEP)"
    continue
  fi

  if [[ "$(python3 -c "$py_has_col" "$COLS_JSON" "$c")" == "YES" ]]; then
    curl -fsS -X DELETE "$QDRANT/collections/$c" | python3 -m json.tool >/dev/null || true
    PASS "Deleted collection: $c"
  else
    WARN "Not present: $c"
  fi
done

STEP "4) Re-list collections (confirm clean)"
curl -fsS "$QDRANT/collections" | python3 -m json.tool
PASS "Qdrant collection cleanup complete"
