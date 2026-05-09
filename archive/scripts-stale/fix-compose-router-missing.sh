#!/usr/bin/env bash
set -Eeuo pipefail
PASS(){ echo -e "✅  $1"; }
FAIL(){ echo -e "❌  $1"; exit 1; }
STEP(){ echo -e "\n🔹 $1"; }
trap 'FAIL "Aborted (line $LINENO). Last command: $BASH_COMMAND"' ERR

BASE="$HOME/ai-os"
COMPOSE="$BASE/docker-compose.yml"
cd "$BASE"
[[ -f "$COMPOSE" ]] || FAIL "Missing $COMPOSE"

STEP "0) Backup compose"
ts="$(date +%Y%m%d_%H%M%S)"
cp -a "$COMPOSE" "$COMPOSE.bak.$ts"
PASS "Backed up -> docker-compose.yml.bak.$ts"

STEP "1) Write corrected docker-compose.yml (adds router service, keeps others)"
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

  qdrant:
    image: qdrant/qdrant:latest
    container_name: ai-qdrant
    restart: unless-stopped
    ports:
      - "6333:6333"
    volumes:
      - ./data/qdrant:/qdrant/storage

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
      EXTRA_ARGS: "--listen 0.0.0.0 --port 8188"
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

  stt-whisper:
    image: onerahmet/openai-whisper-asr-webservice:latest
    container_name: ai-stt
    restart: unless-stopped
    ports:
      - "8001:9000"
    environment:
      ASR_MODEL: small
      ASR_ENGINE: openai_whisper
    volumes:
      - ./data/whisper:/root/.cache
      - ./data/shared:/data/shared
    deploy:
      resources:
        reservations:
          devices:
            - driver: nvidia
              capabilities: [gpu]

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
    build:
      context: ./router
      dockerfile: Dockerfile
    image: ai-os-router:phase4
    container_name: ai-router
    restart: unless-stopped
    ports:
      - "8010:8010"
    environment:
      - QDRANT_URL=http://qdrant:6333
      - QDRANT_COLLECTION=memories
      - EMBEDDING_DIM=384
      - VLLM_URL=http://vllm:8000
    depends_on:
      - qdrant
      - vllm

networks:
  default:
    name: ai-os
YAML

PASS "docker-compose.yml rewritten with router block"

STEP "2) Validate compose"
docker compose config > /dev/null
PASS "docker compose config OK"

STEP "3) Build + restart router"
docker compose build --no-cache router
docker compose up -d router
PASS "Router rebuilt + restarted"

STEP "4) Health check"
curl -fsS http://localhost:8010/health | python3 -m json.tool
PASS "Router /health OK"
