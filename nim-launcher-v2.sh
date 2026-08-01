#!/usr/bin/env bash
set -Eeuo pipefail

# --- CONFIGURATION ---
WORKDIR="${WORKDIR:-$HOME/ai-os}"
NIM_IMAGE="${IMAGE:-nvcr.io/nim/meta/llama-3.1-8b-instruct:latest}"
NIM_NAME="ai-nim-server"
HOST_PORT="8002"
# ---------------------

# Formatting
BOLD='\033[1m'
GREEN='\033[0;32m'
RED='\033[0;31m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

pass() { echo -e "${GREEN}✅ $*${NC}"; }
info() { echo -e "${BOLD}ℹ️  $*${NC}"; }
warn() { echo -e "${YELLOW}⚠️  $*${NC}"; }
fail() { echo -e "${RED}❌ $*${NC}"; exit 1; }

# Check for .env
if [ -f "$WORKDIR/.env" ]; then
    set -a; source "$WORKDIR/.env"; set +a
else
    warn ".env file not found in $WORKDIR. Assuming NGC_API_KEY is already exported."
fi

[[ -n "${NGC_API_KEY:-}" ]] || fail "NGC_API_KEY is missing. Please set it in your environment or .env file."

# --- STEP 1: DIAGNOSE VRAM ---
info "=== STEP 1: VRAM Diagnosis ==="

# Get total memory of GPU 0
TOTAL_MEM=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -n 1)
info "Detected GPU with ${TOTAL_MEM} MiB VRAM."

# Function to get current VRAM usage
get_used_vram() {
    nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -n 1
}

USED_MEM=$(get_used_vram)
info "Current VRAM Usage: ${USED_MEM} MiB"

CONFLICT_CONTAINERS=()

if [ "$USED_MEM" -gt 2000 ]; then
    warn "High VRAM usage detected. Identifying blockers..."
    
    # Get PIDs of processes using GPU
    # Format: GPU_UUID, PID, USED_MEM, PROCESS_NAME
    nvidia-smi --query-compute-apps=pid,used_memory,process_name --format=csv,noheader > /tmp/gpu_procs.csv
    
    while IFS=, read -r pid mem name; do
        # Clean whitespace
        pid=$(echo "$pid" | xargs)
        
        # Check if PID belongs to a Docker container
        cid=$(docker ps -q --filter "ancestor-of=$pid" 2>/dev/null || true)
        
        if [ -n "$cid" ]; then
            cname=$(docker inspect --format '{{.Name}}' "$cid" | sed 's#^/##')
            warn "Container blocking VRAM: $cname (PID $pid)"
            CONFLICT_CONTAINERS+=("$cname")
        else
            warn "HOST Process blocking VRAM: $name (PID $pid)"
            warn "Script cannot safely stop host processes. Please kill PID $pid manually."
            read -p "Attempt to kill host PID $pid? [y/N] " -n 1 -r
            echo
            if [[ $REPLY =~ ^[Yy]$ ]]; then
                sudo kill -9 "$pid"
                pass "Killed PID $pid"
            else
                fail "Cannot proceed while VRAM is blocked by host process."
            fi
        fi
    done < /tmp/gpu_procs.csv
fi

# Unique containers only
CONFLICT_CONTAINERS=($(printf "%s\n" "${CONFLICT_CONTAINERS[@]:-}" | sort -u))

# --- STEP 2: CLEAR THE RUNWAY ---
if [ ${#CONFLICT_CONTAINERS[@]} -gt 0 ]; then
    info "=== STEP 2: Stopping Conflicting Containers ==="
    for c in "${CONFLICT_CONTAINERS[@]}"; do
        info "Stopping $c..."
        docker stop "$c" >/dev/null
    done
    
    info "Waiting for VRAM to release..."
    # Smart wait loop (max 30s)
    for i in {1..30}; do
        CURRENT=$(get_used_vram)
        if [ "$CURRENT" -lt 1500 ]; then
            pass "VRAM cleared. Usage now: ${CURRENT} MiB"
            break
        fi
        sleep 1
        echo -n "."
    done
    echo ""
    
    # Final check
    FINAL_MEM=$(get_used_vram)
    if [ "$FINAL_MEM" -gt 2000 ]; then
        fail "VRAM did not clear fully (Still ${FINAL_MEM} MiB). A zombie process might be stuck. Reboot recommended."
    fi
else
    pass "VRAM is clear. Proceeding."
fi

# --- STEP 3: LAUNCH NIM ---
info "=== STEP 3: Launching NVIDIA NIM ==="

# Clean up old NIM container if it exists
if docker ps -a --format '{{.Names}}' | grep -q "^${NIM_NAME}$"; then
    docker rm -f "$NIM_NAME" >/dev/null
fi

# Start NIM
docker run -d --name "$NIM_NAME" \
  --gpus all \
  --shm-size=16g \
  -e NGC_API_KEY="$NGC_API_KEY" \
  -v "$WORKDIR/data/nim-cache:/opt/nim/.cache" \
  -p "${HOST_PORT}:8000" \
  "$NIM_IMAGE" >/dev/null

info "NIM container started. Waiting for health check (this takes ~30-60s)..."

# Wait for NIM to be ready
NIM_READY=0
for i in {1..120}; do
    if curl -s "http://127.0.0.1:${HOST_PORT}/v1/health/ready" | grep -q "ready"; then
        NIM_READY=1
        break
    fi
    echo -n "."
    sleep 2
done
echo ""

if [ "$NIM_READY" -eq 1 ]; then
    pass "NIM is UP and READY on port ${HOST_PORT}!"
else
    docker logs "$NIM_NAME" | tail -n 20
    fail "NIM failed to initialize within 4 minutes. Check logs above."
fi

# --- STEP 4: OPTIMIZE FOR CO-EXISTENCE ---
info "=== STEP 4: Optimization & Co-existence ==="

NIM_MEM=$(get_used_vram)
FREE_MEM=$((TOTAL_MEM - NIM_MEM))

info "NIM VRAM Usage: ~${NIM_MEM} MiB"
pass "Available VRAM for other apps: ~${FREE_MEM} MiB"

# Calculate values for the user
# Convert to GB for easier reading
FREE_GB=$((FREE_MEM / 1024))
VLLM_PERCENT=$(awk "BEGIN {print $FREE_MEM/$TOTAL_MEM - 0.05}" 2>/dev/null) # Reserve 5% buffer

echo -e "\n${BOLD}To run your other apps alongside NIM, update your configs with these values:${NC}"
echo "---------------------------------------------------"
echo -e "${BOLD}1. For vLLM:${NC}"
echo "   Set Environment Variable: GPU_MEMORY_UTILIZATION=$VLLM_PERCENT"
echo -e "   ${YELLOW}(Strict limit to prevent it from crashing NIM)${NC}"
echo ""
echo -e "${BOLD}2. For Ollama:${NC}"
echo "   Run command: OLLAMA_GPU_MEMORY_LIMIT=${FREE_MEM} ollama serve"
echo ""
echo -e "${BOLD}3. For ComfyUI:${NC}"
echo "   Argument: --vram-high-vram" 
echo "   (Note: ComfyUI is aggressive. Only run generation when NIM is idle if possible)"
echo "---------------------------------------------------"

read -p "Do you want to attempt restarting the stopped containers now? [y/N] " -n 1 -r
echo
if [[ $REPLY =~ ^[Yy]$ ]]; then
    for c in "${CONFLICT_CONTAINERS[@]}"; do
        info "Starting $c..."
        docker start "$c"
    done
    pass "All containers restarted. Monitor stability."
else
    info "Keeping other containers stopped for now."
fi
