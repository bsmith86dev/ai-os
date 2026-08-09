#!/usr/bin/env bash
set -Eeuo pipefail

PASS(){ echo -e "✅  $*"; }
INFO(){ echo -e "ℹ️  $*"; }
WARN(){ echo -e "⚠️  $*"; }
FAIL(){ echo -e "❌  $*"; exit 1; }

WORKDIR="${WORKDIR:-$HOME/ai-os}"
ENV_FILE="${ENV_FILE:-$WORKDIR/.env}"
IMAGE="${IMAGE:-nvcr.io/nim/meta/llama-3.1-8b-instruct:latest}"
HOST_PORT="${HOST_PORT:-8002}"
CONTAINER_PORT="${CONTAINER_PORT:-8000}"
CACHE_DIR="$WORKDIR/data/nim-cache"

cd "$WORKDIR" || FAIL "Missing workdir: $WORKDIR"
mkdir -p "$CACHE_DIR"

LOG_DIR="$WORKDIR/diag"
mkdir -p "$LOG_DIR"
LOG_FILE="$LOG_DIR/nim_clean_gpu_$(date +%Y%m%d-%H%M%S).log"
exec > >(tee -a "$LOG_FILE") 2>&1
trap 'echo; WARN "Log: '"$LOG_FILE"'"; FAIL "Aborted (line $LINENO). Last: $BASH_COMMAND"' ERR

command -v docker >/dev/null 2>&1 || FAIL "docker not found"
docker info >/dev/null 2>&1 || FAIL "Docker daemon not reachable"

[[ -f "$ENV_FILE" ]] || FAIL ".env not found: $ENV_FILE"
set -a; source "$ENV_FILE"; set +a
[[ -n "${NGC_API_KEY:-}" ]] || FAIL "NGC_API_KEY missing in .env"
INFO "NGC_API_KEY length: ${#NGC_API_KEY} (not printed)"

INFO "=== Snapshot: running containers ==="
docker ps --format 'table {{.Names}}\t{{.Image}}\t{{.Status}}'

INFO "=== Snapshot: GPU ==="
if command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi || true
else
  WARN "nvidia-smi not found in this shell (WSL). Continuing."
fi

# Known GPU hogs in your stack
HOGS=(ai-vllm ai-comfyui)
STOPPED=()

INFO "=== Freeing VRAM window (stopping GPU hogs if running) ==="
for c in "${HOGS[@]}"; do
  if docker ps --format '{{.Names}}' | grep -qx "$c"; then
    docker stop "$c" >/dev/null
    STOPPED+=("$c")
    PASS "Stopped $c"
  fi
done

if ((${#STOPPED[@]}==0)); then
  WARN "No ai-vllm/ai-comfyui were running. If NIM still fails, something else is pinning VRAM."
fi

sleep 4
if command -v nvidia-smi >/dev/null 2>&1; then
  INFO "=== GPU after stop ==="
  nvidia-smi || true
fi

# Port check
if ss -ltn 2>/dev/null | awk '{print $4}' | grep -Eq "[:.]${HOST_PORT}\$"; then
  FAIL "Host port ${HOST_PORT} is in use. Re-run with HOST_PORT=8003"
fi

INFO "=== Run NIM on localhost:${HOST_PORT} (poll up to 240s) ==="
set +e
docker run --rm --gpus all --shm-size=16g \
  -e NGC_API_KEY \
  -v "$CACHE_DIR:/opt/nim/.cache" \
  -p "${HOST_PORT}:${CONTAINER_PORT}" \
  "$IMAGE" &
PID=$!
set -e

OK=0
for i in {1..240}; do
  if curl -fsS "http://127.0.0.1:${HOST_PORT}/v1/models" >/dev/null 2>&1; then
    OK=1
    break
  fi
  sleep 1
done

INFO "Stopping NIM test container"
kill "$PID" >/dev/null 2>&1 || true
wait "$PID" >/dev/null 2>&1 || true

INFO "=== Restore GPU hogs ==="
for c in "${STOPPED[@]}"; do
  docker start "$c" >/dev/null
  PASS "Started $c"
done

echo
INFO "==== RESULT ===="
if [[ "$OK" -eq 1 ]]; then
  PASS "NIM becomes healthy when vLLM/ComfyUI are stopped => VRAM contention confirmed."
  INFO "Next move: Decide who owns the GPU at a time:"
  INFO "  Option A (recommended): keep vLLM as primary; run NIM only when you need it (toggle profile in compose)."
  INFO "  Option B: dedicate GPU to NIM and move vLLM to CPU or a smaller model."
  INFO "Quick test command when NIM is running:"
  echo "curl -sS http://127.0.0.1:${HOST_PORT}/v1/models | head"
else
  FAIL "NIM still not runnable even with vLLM/ComfyUI stopped. Something else is pinning VRAM/device."
fi

PASS "Log: $LOG_FILE"
