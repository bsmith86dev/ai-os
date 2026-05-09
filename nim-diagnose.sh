#!/usr/bin/env bash
set -Eeuo pipefail

# ---------- UI helpers ----------
ts(){ date +"%Y-%m-%d %H:%M:%S"; }
PASS(){ echo -e "✅  $*"; }
INFO(){ echo -e "ℹ️  $*"; }
WARN(){ echo -e "⚠️  $*"; }
FAIL(){ echo -e "❌  $*"; exit 1; }

LOG_DIR="${LOG_DIR:-$HOME/ai-os/diag}"
mkdir -p "$LOG_DIR"
LOG_FILE="$LOG_DIR/nim_diag_$(date +%Y%m%d-%H%M%S).log"
exec > >(tee -a "$LOG_FILE") 2>&1

trap 'echo; FAIL "Aborted (line $LINENO). Last: $BASH_COMMAND";' ERR

# ---------- Config ----------
WORKDIR="${WORKDIR:-$HOME/ai-os}"
ENV_FILE="${ENV_FILE:-$WORKDIR/.env}"
REGISTRY="${REGISTRY:-nvcr.io}"
IMAGE="${IMAGE:-nvcr.io/nim/meta/llama-3.1-8b-instruct:latest}"
# Host port you intend to use for NIM if/when it runs (avoid conflicts with your vLLM 8000)
HOST_PORT="${HOST_PORT:-8002}"
CONTAINER_PORT="${CONTAINER_PORT:-8000}"

# ---------- Preconditions ----------
cd "$WORKDIR" 2>/dev/null || FAIL "Workdir not found: $WORKDIR"
command -v docker >/dev/null 2>&1 || FAIL "docker not found in PATH"

INFO "Log: $LOG_FILE"
INFO "Workdir: $WORKDIR"
INFO "Target image: $IMAGE"
INFO "Planned ports: host ${HOST_PORT} -> container ${CONTAINER_PORT}"

# ---------- Docker engine health ----------
INFO "Docker: $(docker version --format '{{.Server.Version}}' 2>/dev/null || echo 'unknown')"
if ! docker info >/dev/null 2>&1; then
  FAIL "Docker daemon not reachable. Is Docker Desktop running?"
fi
PASS "Docker daemon reachable"

# ---------- Port conflict check ----------
if ss -ltn 2>/dev/null | awk '{print $4}' | grep -Eq "[:.]${HOST_PORT}\$"; then
  WARN "Host port ${HOST_PORT} is already in use. Pick a different HOST_PORT (e.g. 8003)."
else
  PASS "Host port ${HOST_PORT} appears free"
fi

# ---------- Load .env safely ----------
[[ -f "$ENV_FILE" ]] || FAIL ".env not found at: $ENV_FILE"
INFO "Loading env from: $ENV_FILE"
set -a
# shellcheck disable=SC1090
source "$ENV_FILE"
set +a

# Validate key without printing it
[[ -n "${NGC_API_KEY:-}" ]] || FAIL "NGC_API_KEY is not set in .env"
KEYLEN="${#NGC_API_KEY}"
INFO "NGC_API_KEY length: $KEYLEN (will NOT print key)"
[[ "$KEYLEN" -ge 20 ]] || WARN "NGC_API_KEY looks unusually short; may be wrong"

# ---------- GPU quick check (non-fatal) ----------
if command -v nvidia-smi >/dev/null 2>&1; then
  INFO "nvidia-smi (host) summary:"
  nvidia-smi -L || true
else
  WARN "nvidia-smi not found on host (WSL). Not fatal."
fi

# ---------- Deterministic login ----------
INFO "Clearing existing nvcr credentials to avoid 'last year's token' ambiguity"
docker logout "$REGISTRY" >/dev/null 2>&1 || true

INFO "Logging into ${REGISTRY} with provided NGC_API_KEY (non-interactive)"
if printf '%s' "$NGC_API_KEY" | docker login "$REGISTRY" -u '$oauthtoken' --password-stdin; then
  PASS "docker login succeeded (deterministic)"
else
  echo
  WARN "Non-interactive login failed. Falling back to interactive login prompt."
  WARN "When prompted: Username = \$oauthtoken, Password = (paste NGC_API_KEY)"
  docker login "$REGISTRY" || FAIL "Interactive login failed"
  PASS "docker login succeeded (interactive fallback)"
fi

# ---------- Pull test (this is the real entitlement gate) ----------
INFO "Attempting pull: $IMAGE"
PULL_OUT="$LOG_DIR/nim_pull_$(date +%Y%m%d-%H%M%S).txt"
set +e
docker pull "$IMAGE" | tee "$PULL_OUT"
RC=${PIPESTATUS[0]}
set -e

if [[ $RC -ne 0 ]]; then
  echo
  INFO "---- DIAGNOSIS ----"
  if grep -qi "Payment Required" "$PULL_OUT"; then
    FAIL "PULL BLOCKED: 'Payment Required' => Auth OK, but account lacks entitlement for this NIM image. Next step: fix NGC entitlements/EULA on NVIDIA side or use non-gated images. (See log for proof)"
  elif grep -qi "unauthorized\|authentication required\|denied" "$PULL_OUT"; then
    FAIL "AUTH FAILURE: Unauthorized/Denied => wrong key or login not applied. Re-check .env key and rerun."
  elif grep -qi "not found\|manifest unknown" "$PULL_OUT"; then
    FAIL "IMAGE/TAG ISSUE: Not found/manifest unknown => image name/tag wrong for your account/region. Try a different tag."
  else
    FAIL "PULL FAILED: Unknown error. Review: $PULL_OUT"
  fi
else
  PASS "Image pulled successfully"
fi

# ---------- Optional: quick run smoke test (no compose changes) ----------
INFO "Smoke-running container on localhost:${HOST_PORT} (will auto-remove)"
CACHE_DIR="$WORKDIR/data/nim-cache"
mkdir -p "$CACHE_DIR"

set +e
docker run --rm --gpus all \
  --shm-size=16g \
  -e NGC_API_KEY \
  -v "$CACHE_DIR:/opt/nim/.cache" \
  -p "${HOST_PORT}:${CONTAINER_PORT}" \
  "$IMAGE" &
CID_PID=$!
set -e

INFO "Waiting briefly for service to start (10s max)"
for i in {1..10}; do
  sleep 1
  if curl -fsS "http://127.0.0.1:${HOST_PORT}/v1/models" >/dev/null 2>&1; then
    PASS "NIM is responding on http://127.0.0.1:${HOST_PORT}/v1/models"
    kill "$CID_PID" >/dev/null 2>&1 || true
    wait "$CID_PID" >/dev/null 2>&1 || true
    PASS "Smoke test complete"
    echo
    INFO "---- PROGNOSIS ----"
    INFO "Next step: add nim-llm service to compose using ports ${HOST_PORT}:${CONTAINER_PORT} and internal URL http://nim-llm:${CONTAINER_PORT}"
    exit 0
  fi
done

WARN "NIM did not respond within 10s. Capturing last logs (if any)."
WARN "If the container is still running, check GPU memory and logs."
kill "$CID_PID" >/dev/null 2>&1 || true
wait "$CID_PID" >/dev/null 2>&1 || true

FAIL "Smoke test did not become healthy. Review $LOG_FILE and pull output $PULL_OUT for next refinements."
