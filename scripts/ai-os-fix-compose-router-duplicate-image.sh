#!/usr/bin/env bash
set -Eeuo pipefail

PASS(){ echo -e "✅  $1"; }
FAIL(){ echo -e "❌  $1"; exit 1; }
STEP(){ echo -e "\n🔹 $1"; }

trap 'FAIL "Aborted (line $LINENO). Last command: $BASH_COMMAND"' ERR

BASE="$HOME/ai-os"
cd "$BASE"

COMPOSE="$BASE/docker-compose.yml"
[[ -f "$COMPOSE" ]] || FAIL "Missing $COMPOSE"

ts="$(date +%Y%m%d_%H%M%S)"
cp -a "$COMPOSE" "$COMPOSE.bak.$ts"
PASS "Backup created: docker-compose.yml.bak.$ts"

STEP "1) Remove duplicate image keys under router service (keep first image line only)"
python3 - <<'PY'
from pathlib import Path

p = Path.home() / "ai-os" / "docker-compose.yml"
lines = p.read_text().splitlines(True)

def ind(s: str) -> int:
    return len(s) - len(s.lstrip(" "))

# find router:
router_idx = None
for i, ln in enumerate(lines):
    if ln.strip() == "router:" and ind(ln) >= 2:
        router_idx = i
        break
if router_idx is None:
    raise SystemExit("Could not find router service")

router_indent = ind(lines[router_idx])
key_indent = router_indent + 2

# router block end
end = len(lines)
for j in range(router_idx + 1, len(lines)):
    ln = lines[j]
    if ln.strip() and ind(ln) <= router_indent and not ln.lstrip().startswith(("#","-")):
        end = j
        break

out = []
image_count = 0

for i, ln in enumerate(lines):
    in_router = (i >= router_idx and i < end)
    if in_router and ind(ln) == key_indent and ln.lstrip().startswith("image:"):
        image_count += 1
        if image_count == 1:
            out.append(ln)  # keep first
        else:
            continue        # drop duplicates
    else:
        out.append(ln)

p.write_text("".join(out))
print(f"router image keys found: {image_count} (kept 1, removed {max(0, image_count-1)})")
PY

PASS "Duplicate image cleanup done"

STEP "2) Validate compose"
docker compose config >/dev/null
PASS "docker-compose.yml is valid now"

STEP "3) Show router section"
docker compose config | sed -n '/^\s*router:\s*$/,/^[a-zA-Z0-9_-]\+:\s*$/p' | sed -n '1,220p' || true
PASS "Router section printed"

PASS "IMAGE DUPLICATE FIX COMPLETE"
