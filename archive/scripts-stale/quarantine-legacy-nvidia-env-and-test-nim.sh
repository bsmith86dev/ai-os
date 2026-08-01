#!/usr/bin/env bash
set -Eeuo pipefail

PASS(){ echo -e "✅  $*"; }
INFO(){ echo -e "ℹ️  $*"; }
WARN(){ echo -e "⚠️  $*"; }
FAIL(){ echo -e "❌  $*"; exit 1; }

WORKDIR="${WORKDIR:-$HOME/ai-os}"
REGISTRY_IMAGE="${REGISTRY_IMAGE:-nvcr.io/nim/meta/llama-3.1-8b-instruct:latest}"
HOST_PORT="${HOST_PORT:-8002}"
CONTAINER_PORT="${CONTAINER_PORT:-8000}"
LEGACY_CONTAINER="${LEGACY_CONTAINER:-nvidia-app-1}"  # from your docker ps output
CACHE_DIR="$WORKDIR/data/nim-cache"
ENV_FILE="$WORKDIR/.env"

cd "$WORKDIR" || FAIL "Missing workdir: $WORKDIR"

LOG_DIR="$WORKDIR/diag"
mkdir -p "$LOG_DIR"
LOG_FILE="$LOG_DIR/quarantine_legacy_nim_$(date +%Y%m%d-%H%M%S).log"
exec > >(tee -a "$LOG_FILE") 2>&1

trap 'echo; WARN "Log: '"$LOG_FILE"'"; FAIL "Aborted (line $LINENO). Last: $BASH_COMMAND"' ERR

command -v docker >/dev/null 2>&1 || FAIL "docker not found"
docker info >/dev/null 2>&1 || FAIL "Docker daemon not reachable"

# Load NGC key (needed for NIM)
[[ -f "$ENV_FILE" ]] || FAIL ".env not found: $ENV_FILE"
set -a; source "$ENV_FILE"; set +a
[[ -n "${NGC_API_KEY:-}" ]] || FAIL "NGC_API_KEY missing in .env"
INFO "NGC_API_KEY length: ${#NGC_API_KEY} (not printed)"

mkdir -p "$CACHE_DIR"

INFO "=== Snapshot: running containers ==="
docker ps --format 'table {{.Names}}\t{{.Image}}\t{{.Status}}'

INFO "=== GPU snapshot (best effort) ==="
if command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi || true
  INFO "Processes holding GPU (if shown):"
  nvidia-smi pmon -c 1 2>/dev/null || true
else
  WARN "nvidia-smi not found in this shell (WSL). Continuing."
fi

# Check legacy container existence
EXISTS=0
if docker ps -a --format '{{.Names}}' | grep -qx "$LEGACY_CONTAINER"; then
  EXISTS=1
  INFO "Found legacy container: $LEGACY_CONTAINER"
else
  WARN "Legacy container $LEGACY_CONTAINER not found. Will still run NIM test."
fi

WAS_RUNNING=0
if [[ "$EXISTS" -eq 1 ]] && docker ps --format '{{.Names}}' | grep -qx "$LEGACY_CONTAINER"; then
  WAS_RUNNING=1
fi

# Stop legacy container if running
if [[ "$WAS_RUNNING" -eq 1 ]]; then
  INFO "Stopping legacy container (reversible): $LEGACY_CONTAINER"
  docker stop "$LEGACY_CONTAINER" >/dev/null
  PASS "Stopped $LEGACY_CONTAINER"
  sleep 3
else
  INFO "Legacy container not running (or not present); skipping stop."
fi

# Ensure port free
if ss -ltn 2>/dev/null | awk '{print $4}' | grep -Eq "[:.]${HOST_PORT}\$"; then
  FAIL "Host port ${HOST_PORT} is in use. Re-run with HOST_PORT=8003"
fi

INFO "=== Running NIM (smoke test) on localhost:${HOST_PORT} (up to 180s) ==="
set +e
docker run --rm --gpus all --shm-size=16g \
  -e NGC_API_KEY \
  -v "$CACHE_DIR:/opt/nim/.cache" \
  -p "${HOST_PORT}:${CONTAINER_PORT}" \
  "$REGISTRY_IMAGE" &
PID=$!
set -e

OK=0
for i in {1..180}; do
  if curl -fsS "http://127.0.0.1:${HOST_PORT}/v1/models" >/dev/null 2>&1; then
    OK=1
    break
  fi
  sleep 1
done

INFO "Stopping NIM test container"
kill "$PID" >/dev/null 2>&1 || true
wait "$PID" >/dev/null 2>&1 || true

# Restore legacy container to prior state
if [[ "$WAS_RUNNING" -eq 1 ]]; then
  INFO "Restoring legacy container: $LEGACY_CONTAINER"
  docker start "$LEGACY_CONTAINER" >/dev/null
  PASS "Restored $LEGACY_CONTAINER"
fi

echo
INFO "==== RESULT ===="
if [[ "$OK" -eq 1 ]]; then
  PASS "NIM became healthy when legacy container was quarantined."
  INFO "Diagnosis: legacy dev-environment was likely pinning GPU contexts/VRAM."
  INFO "Next step: keep $LEGACY_CONTAINER stopped while running NIM, or rebuild/retire it."
  INFO "To run NIM in compose safely: map host 8002->8000 and point OpenWebUI/Router to http://nim-llm:8000"
else
  FAIL "NIM still did NOT become healthy. Legacy container not the only blocker."
fi

PASS "Log saved: $LOG_FILE"
