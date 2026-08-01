#!/usr/bin/env bash
set -Eeuo pipefail

PASS(){ echo -e "✅  $1"; }
WARN(){ echo -e "⚠️  $1"; }
FAIL(){ echo -e "❌  $1"; exit 1; }
STEP(){ echo -e "\n🔹 $1"; }

trap 'FAIL "Aborted (line $LINENO). Last command: $BASH_COMMAND"' ERR

BASE="$HOME/ai-os"
ROUTER="$BASE/router"
cd "$BASE"

STEP "1) Show current ownership of router cache paths (if any)"
ls -la "$ROUTER" || true
ls -la "$ROUTER/__pycache__" 2>/dev/null || true

STEP "2) Remove stale pycache + pyc files (safe)"
# Remove both host pycache and any weird pyc names
rm -rf "$ROUTER/__pycache__" || true
find "$ROUTER" -maxdepth 2 -type f -name "*.pyc" -delete || true
PASS "Cleared router/__pycache__ and *.pyc"

STEP "3) Ensure router dir is writable by current user"
# If previous runs created root-owned files inside router/, fix them
sudo chown -R "$(id -u)":"$(id -g)" "$ROUTER"
sudo chmod -R u+rwX,go+rX "$ROUTER"
PASS "Ownership/permissions normalized under router/"

STEP "4) Compile-check router/main.py (with pyc writing enabled)"
python3 -m py_compile "$ROUTER/main.py"
PASS "router/main.py compiles cleanly"

STEP "5) Fallback compile mode (no .pyc) — for extra safety"
python3 -B -c "import py_compile; py_compile.compile('$ROUTER/main.py', doraise=True); print('ok')"
PASS "router/main.py compiles cleanly (no-pyc mode)"

STEP "6) Done"
PASS "Permission issue fixed"
