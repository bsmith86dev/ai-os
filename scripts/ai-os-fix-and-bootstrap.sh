#!/usr/bin/env bash
set -Eeuo pipefail

PASS() { echo -e "✅  $1"; }
FAIL() { echo -e "❌  $1"; exit 1; }
STEP() { echo -e "\n🔹 $1"; }

trap 'FAIL "Script aborted unexpectedly (line $LINENO)"' ERR

BASE="$HOME/ai-os"
COMPOSE="$BASE/docker-compose.yml"
BACKUP="$BASE/docker-compose.yml.broken.$(date +%s)"

STEP "Step 1: Backup existing docker-compose.yml"

test -f "$COMPOSE" || FAIL "docker-compose.yml not found"
cp "$COMPOSE" "$BACKUP"
PASS "Backup created: $(basename "$BACKUP")"

STEP "Step 2: Writing clean foundation docker-compose.yml"

cat > "$COMPOSE" <<'YAML'
services:
  ollama:
    image: ollama/ollama:latest
    container_name: ai-ollama
    restart: unless-stopped
    ports:
      - "11435:11434"
    volumes:
      - ./data/ollama:/root/.ollama
    deploy:
      resources:
        reservations:
          devices:
            - driver: nvidia
              capabilities: [gpu]

  vllm:
    image: vllm/vllm-openai:latest
    container_name: ai-vllm
    restart: unless-stopped
    ports:
      - "8000:8000"
    volumes:
      - ./models:/models
      - ./data/vllm:/root/.cache
    environment:
      HF_HOME: /root/.cache/huggingface
      TRANSFORMERS_CACHE: /root/.cache/huggingface
    command: >
      --model /models/Qwen2.5-Coder-7B-Instruct
      --served-model-name qwen2.5-coder
      --host 0.0.0.0
      --port 8000
      --dtype auto
      --max-model-len 8192
    deploy:
      resources:
        reservations:
          devices:
            - driver: nvidia
              capabilities: [gpu]

  comfyui:
    image: ashleykza/comfyui:latest
    container_name: ai-comfyui
    restart: unless-stopped
    ports:
      - "8188:3001"
    volumes:
      - ./data/comfyui:/workspace
      - ./data/shared:/data/shared
    environment:
      NVIDIA_VISIBLE_DEVICES: all
    deploy:
      resources:
        reservations:
          devices:
            - driver: nvidia
              capabilities: [gpu]

  stt-whisper:
    image: onerahmet/openai-whisper-asr-webservice:latest
    container_name: ai-stt
    restart: unless-stopped
    ports:
      - "8001:9000"
    volumes:
      - ./data/whisper:/root/.cache
      - ./data/shared:/data/shared

  tts-piper:
    image: rhasspy/wyoming-piper:latest
    container_name: ai-tts
    restart: unless-stopped
    ports:
      - "10200:10200"
    volumes:
      - ./data/piper:/data
    command: >
      --voice en_US-lessac-medium

  router:
    image: python:3.12-slim
    container_name: ai-router
    restart: unless-stopped
    ports:
      - "8010:8010"
    working_dir: /app
    volumes:
      - ./router:/app
      - ./data/shared:/data/shared
    environment:
      OLLAMA_URL: http://ollama:11434
      VLLM_URL: http://vllm:8000
      COMFY_URL: http://comfyui:3001
      STT_URL: http://stt-whisper:9000
      TTS_URL: http://tts-piper:10200
      SHARED_DIR: /data/shared
    command: >
      bash -lc "pip install --no-cache-dir fastapi uvicorn httpx pydantic python-multipart &&
      uvicorn main:app --host 0.0.0.0 --port 8010"

networks:
  default:
    name: ai-os
YAML

PASS "docker-compose.yml regenerated"

STEP "Step 3: Validating docker-compose.yml"
docker compose config >/dev/null && PASS "Compose file valid"

STEP "Step 4: Starting AI-OS stack"
docker compose up -d
sleep 6

STEP "Step 5: Health checks"

curl -sf http://localhost:8010/health >/dev/null && PASS "Router healthy"
curl -sf http://localhost:8000/v1/models >/dev/null && PASS "vLLM responding"
curl -sf http://localhost:8188/system_stats >/dev/null && PASS "ComfyUI responding"

echo -e "\n🎉 FOUNDATION REBUILT AND VERIFIED"
