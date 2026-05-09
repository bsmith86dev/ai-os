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
LEGACY="${LEGACY:-nvidia-app-1}"

cd "$WORKDIR" || FAIL "Missing workdir: $WORKDIR"
mkdir -p "$CACHE_DIR" "$WORKDIR/diag"

LOG_FILE="$WORKDIR/diag/nim_gpu_owner_$(date +%Y%m%d-%H%M%S).log"
exec > >(tee -a "$LOG_FILE") 2>&1
trap 'echo; WARN "Log: '"$LOG_FILE"'"; FAIL "Aborted (line $LINENO). Last: $BASH_COMMAND"' ERR

command -v docker >/dev/null 2>&1 || FAIL "docker not found"
docker info >/dev/null 2>&1 || FAIL "Docker daemon not reachable"

[[ -f "$ENV_FILE" ]] || FAIL ".env not found: $ENV_FILE"
set -a; source "$ENV_FILE"; set +a
[[ -n "${NGC_API_KEY:-}" ]] || FAIL "NGC_API_KEY missing in .env"
INFO "NGC_API_KEY length: ${#NGC_API_KEY} (not printed)"

INFO "=== SNAPSHOT: docker ps ==="
docker ps --format 'table {{.Names}}\t{{.Image}}\t{{.Status}}'

INFO "=== SNAPSHOT: nvidia-smi (before) ==="
if command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi || true
  echo
  INFO "=== GPU PROCESSES (before) ==="
  nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader 2>/dev/null || true
else
  WARN "nvidia-smi not available in this shell."
fi

INFO "=== Detect GPU-capable containers ==="
GPU_CONTAINERS=()
while IFS= read -r id; do
  name="$(docker inspect -f '{{.Name}}' "$id" | sed 's#^/##')"

  # Detect GPU request or NVIDIA env flags
  has_devreq="$(docker inspect -f '{{json .HostConfig.DeviceRequests}}' "$id" 2>/dev/null || echo 'null')"
  envs="$(docker inspect -f '{{range .Config.Env}}{{println .}}{{end}}' "$id" 2>/dev/null || true)"

  if echo "$has_devreq" | grep -qi 'nvidia\|gpu\|capabilities' \
     || echo "$envs" | grep -qiE '^NVIDIA_VISIBLE_DEVICES=|^NVIDIA_DRIVER_CAPABILITIES='; then
    GPU_CONTAINERS+=("$name")
  fi
done < <(docker ps -q)

# Add legacy if present+running (it often doesn't show GPU flags but still pins VRAM)
if docker ps --format '{{.Names}}' | grep -qx "$LEGACY"; then
  GPU_CONTAINERS+=("$LEGACY")
fi

# uniq
GPU_CONTAINERS=($(printf "%s\n" "${GPU_CONTAINERS[@]:-}" | awk 'NF{print}' | awk '!seen[$0]++'))

if ((${#GPU_CONTAINERS[@]}==0)); then
  WARN "No GPU-capable containers detected (by flags). Still proceeding."
else
  INFO "GPU-capable containers detected:"
  printf ' - %s\n' "${GPU_CONTAINERS[@]}"
fi

STOPPED=()
INFO "=== STOPPING GPU-capable containers (reversible) ==="
for c in "${GPU_CONTAINERS[@]:-}"; do
  if docker ps --format '{{.Names}}' | grep -qx "$c"; then
    docker stop "$c" >/dev/null
    STOPPED+=("$c")
    PASS "Stopped $c"
  fi
done

sleep 4

INFO "=== SNAPSHOT: nvidia-smi (after stopping GPU containers) ==="
if command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi || true
  echo
  INFO "=== GPU PROCESSES (after) ==="
  nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader 2>/dev/null || true
fi

# Port check
if ss -ltn 2>/dev/null | awk '{print $4}' | grep -Eq "[:.]${HOST_PORT}\$"; then
  FAIL "Host port ${HOST_PORT} is in use. Re-run with HOST_PORT=8003"
fi

INFO "=== RUN NIM on localhost:${HOST_PORT} (poll up to 240s) ==="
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

INFO "=== RESTORE stopped containers ==="
for c in "${STOPPED[@]:-}"; do
  docker start "$c" >/dev/null
  PASS "Started $c"
done

echo
INFO "==== RESULT ===="
if [[ "$OK" -eq 1 ]]; then
  PASS "NIM becomes healthy when ALL GPU containers are stopped."
  INFO "Diagnosis: another container (not vLLM/ComfyUI) is pinning VRAM/context."
  INFO "Next step: we'll identify the specific offender from the 'after stopping' GPU process list + which container stop freed VRAM."
else
  FAIL "NIM still not runnable even after stopping all GPU containers."
fi

PASS "Log: $LOG_FILE"
