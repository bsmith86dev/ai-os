#!/usr/bin/env bash

set -e

echo "🔥 Fixing Elite Stack Network Integration..."

BASE_COMPOSE="docker-compose.yml"
ELITE_COMPOSE="docker-compose.elite.yml"

if [ ! -f "$BASE_COMPOSE" ] || [ ! -f "$ELITE_COMPOSE" ]; then
  echo "❌ Required compose files not found."
  exit 1
fi

echo "🧹 Removing external network declaration from elite compose..."

# Remove entire networks section at bottom of elite file
sed -i '/^networks:/,$d' "$ELITE_COMPOSE"

echo "🔧 Ensuring elite services use ai-network..."

# Replace any ai-os with ai-network
sed -i 's/ai-os/ai-network/g' "$ELITE_COMPOSE"

echo "🔧 Moving original vllm to dev profile..."

sed -i '/^[[:space:]]vllm:/a\  profiles: ["dev"]' "$BASE_COMPOSE"

echo "🔧 Moving ComfyUI to image profile..."

sed -i '/^[[:space:]]comfyui:/a\  profiles: ["image"]' "$BASE_COMPOSE"

echo "🛑 Stopping GPU-heavy containers..."

docker compose stop ai-vllm ai-comfyui 2>/dev/null || true

echo "🚀 Starting Elite Resume Profile..."

docker compose -f docker-compose.yml -f docker-compose.elite.yml --profile resume up -d

echo ""
echo "✅ Running containers:"
docker ps --format "table {{.Names}}\t{{.Status}}\t{{.Ports}}"

echo ""
echo "🧠 GPU status:"
nvidia-smi

echo ""
echo "🎯 Elite Stack should now be active."
