#!/usr/bin/env bash
set -Eeuo pipefail

PASS(){ echo -e "✅  $1"; }
WARN(){ echo -e "⚠️  $1"; }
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

STEP "1) Remove duplicate build keys under router service (keep first build block)"
python3 - <<'PY'
from pathlib import Path

p = Path.home() / "ai-os" / "docker-compose.yml"
lines = p.read_text().splitlines(True)

def indent(s: str) -> int:
    return len(s) - len(s.lstrip(" "))

# Find "router:" service under services:
router_idx = None
for i, ln in enumerate(lines):
    if ln.strip() == "router:":
        # heuristic: must be indented at least 2 spaces (services children)
        if indent(ln) >= 2:
            router_idx = i
            break

if router_idx is None:
    raise SystemExit("Could not find a 'router:' service in docker-compose.yml")

router_indent = indent(lines[router_idx])          # e.g., 2
key_indent = router_indent + 2                     # e.g., 4 (keys under router)
build_lines = []
out = []
i = 0
build_count = 0

def is_router_key_line(ln: str) -> bool:
    return indent(ln) == key_indent and ln.lstrip().startswith(tuple([
        "image:", "build:", "command:", "environment:", "volumes:", "ports:",
        "depends_on:", "restart:", "container_name:", "networks:", "extra_hosts:",
        "healthcheck:", "profiles:"
    ]))

# Pass 1: rewrite, removing duplicate build blocks inside router service only
inside_router = False
while i < len(lines):
    ln = lines[i]

    if i == router_idx:
        inside_router = True
        out.append(ln)
        i += 1
        continue

    if inside_router:
        # Router ends when we hit a line with indent <= router_indent and looks like a new service key
        if ln.strip() and indent(ln) <= router_indent and ln.lstrip().startswith(("-", "#")) is False:
            # leaving router block
            inside_router = False

    if inside_router and indent(ln) == key_indent and ln.lstrip().startswith("build:"):
        build_count += 1
        if build_count == 1:
            # keep the first build block verbatim
            out.append(ln)
            i += 1
            # include everything more-indented than build key (its mapping/list)
            while i < len(lines) and (lines[i].strip() == "" or indent(lines[i]) > key_indent):
                out.append(lines[i])
                i += 1
            continue
        else:
            # DROP this duplicate build block entirely
            i += 1
            while i < len(lines) and (lines[i].strip() == "" or indent(lines[i]) > key_indent):
                i += 1
            continue

    out.append(ln)
    i += 1

p.write_text("".join(out))
print(f"router build keys found: {build_count} (kept 1, removed {max(0, build_count-1)})")
PY

PASS "Duplicate build cleanup done"

STEP "2) Ensure router has a stable image tag (adds if missing)"
python3 - <<'PY'
from pathlib import Path

p = Path.home() / "ai-os" / "docker-compose.yml"
lines = p.read_text().splitlines(True)

def indent(s: str) -> int:
    return len(s) - len(s.lstrip(" "))

router_idx = None
for i, ln in enumerate(lines):
    if ln.strip() == "router:" and indent(ln) >= 2:
        router_idx = i
        break
if router_idx is None:
    raise SystemExit("router service not found")

router_indent = indent(lines[router_idx])
key_indent = router_indent + 2

# Find router block range
end = len(lines)
for j in range(router_idx + 1, len(lines)):
    ln = lines[j]
    if ln.strip() and indent(ln) <= router_indent and not ln.lstrip().startswith(("#","-")):
        end = j
        break

# Check if image exists inside router block
has_image = False
insert_at = None
for j in range(router_idx + 1, end):
    ln = lines[j]
    if indent(ln) == key_indent and ln.lstrip().startswith("image:"):
        has_image = True
        break
    # Prefer inserting after build block if present, else right after router:
    if insert_at is None and indent(ln) == key_indent and (ln.lstrip().startswith("build:") or ln.lstrip().startswith("container_name:")):
        insert_at = j + 1

if not has_image:
    if insert_at is None:
        insert_at = router_idx + 1
    # Use your phase3 tag by default (safe + explicit)
    lines.insert(insert_at, " " * key_indent + "image: ai-os-router:phase3\n")

p.write_text("".join(lines))
print("image_present:", has_image)
PY

PASS "Router image ensured"

STEP "3) Validate compose"
docker compose config >/dev/null
PASS "docker-compose.yml is valid"

STEP "4) Show router section (post-fix)"
docker compose config | sed -n '/^\s*router:\s*$/,/^[a-zA-Z0-9_-]\+:\s*$/p' | sed -n '1,220p' || true
PASS "Router section printed"

PASS "COMPOSE FIX COMPLETE"
