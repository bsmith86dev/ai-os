#!/bin/bash
# ai-os preflight check — verifies host setup for RTX 5090 + Blackwell (sm_120)
#
# Required:
#   - NVIDIA driver >= 555.x (CUDA 12.8+ support)
#   - Docker + nvidia-container-toolkit
#   - >= 32 GB system RAM
#   - >= 200 GB free disk under repo root
#   - WSL2 with GPU passthrough (if on Windows)
#
# Exit codes:
#   0 - all checks pass
#   1 - one or more checks failed (warnings printed)

set -u
PASS=0
FAIL=0
WARN=0

ok()   { echo "  [✓] $1"; PASS=$((PASS+1)); }
fail() { echo "  [✗] $1"; FAIL=$((FAIL+1)); }
warn() { echo "  [!] $1"; WARN=$((WARN+1)); }

echo "================================================================"
echo "ai-os preflight check (RTX 5090 / Blackwell / sm_120)"
echo "================================================================"
echo ""

# ---- 1. NVIDIA driver ----------------------------------------------------
echo "[1/6] NVIDIA driver"
if command -v nvidia-smi &> /dev/null; then
    DRIVER_VER=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -1)
    DRIVER_MAJOR=$(echo "$DRIVER_VER" | cut -d. -f1)
    if [ "$DRIVER_MAJOR" -ge 555 ]; then
        ok "driver $DRIVER_VER >= 555.x"
    else
        fail "driver $DRIVER_VER < 555.x — RTX 5090 needs >= 555.x for CUDA 12.8+"
    fi
    GPU=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)
    ok "GPU detected: $GPU"
else
    fail "nvidia-smi not found (NVIDIA driver missing or wrong PATH)"
fi
echo ""

# ---- 2. CUDA toolkit (via nvcc OR container) -----------------------------
echo "[2/6] CUDA toolkit"
if command -v nvcc &> /dev/null; then
    CUDA_VER=$(nvcc --version 2>/dev/null | grep "release" | sed -E 's/.*release ([0-9]+\.[0-9]+).*/\1/')
    CUDA_MAJOR=$(echo "$CUDA_VER" | cut -d. -f1)
    CUDA_MINOR=$(echo "$CUDA_VER" | cut -d. -f2)
    if [ "$CUDA_MAJOR" -gt 12 ] || ([ "$CUDA_MAJOR" -eq 12 ] && [ "$CUDA_MINOR" -ge 8 ]); then
        ok "CUDA $CUDA_VER >= 12.8"
    else
        warn "CUDA $CUDA_VER < 12.8 (containers ship their own; only matters for host builds)"
    fi
else
    warn "nvcc not on host — containers will supply CUDA 12.8+ runtime"
fi
echo ""

# ---- 3. Docker + GPU runtime ----------------------------------------------
echo "[3/6] Docker + nvidia-container-toolkit"
if command -v docker &> /dev/null; then
    DOCKER_VER=$(docker --version | sed -E 's/Docker version ([0-9.]+).*/\1/')
    ok "docker $DOCKER_VER installed"
    if docker info 2>/dev/null | grep -q "Runtimes:.*nvidia"; then
        ok "nvidia runtime registered"
    else
        warn "nvidia runtime NOT registered in docker info"
    fi
    if docker run --rm --gpus all nvidia/cuda:12.8.0-base-ubuntu22.04 nvidia-smi -L &> /dev/null; then
        ok "container GPU passthrough works"
    else
        fail "container GPU test failed — nvidia-container-toolkit may need install/restart"
    fi
else
    fail "docker not found"
fi
echo ""

# ---- 4. Memory ------------------------------------------------------------
echo "[4/6] System RAM"
if [ -f /proc/meminfo ]; then
    TOTAL_KB=$(grep MemTotal /proc/meminfo | awk '{print $2}')
    TOTAL_GB=$((TOTAL_KB / 1024 / 1024))
    if [ "$TOTAL_GB" -ge 32 ]; then
        ok "${TOTAL_GB} GB RAM (>= 32 GB)"
    elif [ "$TOTAL_GB" -ge 16 ]; then
        warn "${TOTAL_GB} GB RAM — sufficient for basic chat but tight for vLLM + ComfyUI"
    else
        fail "${TOTAL_GB} GB RAM < 16 GB — insufficient"
    fi
fi
echo ""

# ---- 5. Disk --------------------------------------------------------------
echo "[5/6] Disk space (repo root)"
REPO_ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
DISK_AVAIL_GB=$(df -BG "$REPO_ROOT" | tail -1 | awk '{print $4}' | tr -d 'G')
if [ "$DISK_AVAIL_GB" -ge 200 ]; then
    ok "${DISK_AVAIL_GB} GB free under $REPO_ROOT (>= 200 GB)"
elif [ "$DISK_AVAIL_GB" -ge 50 ]; then
    warn "${DISK_AVAIL_GB} GB free — okay for partial install but no room for full model set"
else
    fail "${DISK_AVAIL_GB} GB free < 50 GB — insufficient"
fi
echo ""

# ---- 6. Environment file --------------------------------------------------
echo "[6/6] Environment configuration"
if [ -f "$REPO_ROOT/.env" ]; then
    ok ".env exists"
    REQUIRED=("POSTGRES_PASSWORD" "N8N_ENCRYPTION_KEY" "AIOS_CONSENT_HMAC_KEY")
    for var in "${REQUIRED[@]}"; do
        if grep -q "^${var}=" "$REPO_ROOT/.env" && \
           ! grep -q "^${var}=<set-me" "$REPO_ROOT/.env" && \
           ! grep -q "^${var}=$" "$REPO_ROOT/.env"; then
            ok "$var set"
        else
            warn "$var unset or placeholder"
        fi
    done
else
    fail ".env missing — copy .env.example and fill in values"
fi
echo ""

# ---- Summary --------------------------------------------------------------
echo "================================================================"
echo "Summary: $PASS passed, $WARN warnings, $FAIL failed"
echo "================================================================"

if [ "$FAIL" -gt 0 ]; then
    exit 1
fi
exit 0
