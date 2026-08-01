#!/usr/bin/env bash
set -Eeuo pipefail

PASS(){ echo -e "✅  $1"; }
WARN(){ echo -e "⚠️  $1"; }
FAIL(){ echo -e "❌  $1"; exit 1; }
STEP(){ echo -e "\n🔹 $1"; }

trap 'FAIL "Script aborted (line $LINENO). Last command: $BASH_COMMAND"' ERR

BASE="$HOME/ai-os"
cd "$BASE"

COMPOSE="$BASE/docker-compose.yml"
TESTDIR="$BASE/data/shared/tests"
mkdir -p "$TESTDIR"

need_cmd(){ command -v "$1" >/dev/null 2>&1 || FAIL "Missing command: $1"; }

STEP "0) Prereqs"
need_cmd docker
need_cmd curl
PASS "Runtime prerequisites OK"

STEP "1) Backup current docker-compose.yml (even if broken)"
if [[ -f "$COMPOSE" ]]; then
  cp -a "$COMPOSE" "$COMPOSE.bak.$(date +%Y%m%d_%H%M%S)"
  PASS "Backed up docker-compose.yml"
else
  WARN "docker-compose.yml not found (will create fresh)"
fi

STEP "2) Write clean Phase 3 docker-compose.yml (includes qdrant)"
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
    # keep whatever you currently use: ai-os-router or python:3.12-slim
    # If you already built ai-os-router, prefer that:
    image: ai-os-router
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
      QDRANT_HOST: qdrant
      QDRANT_PORT: "6333"
      QDRANT_COLLECTION: memories
    depends_on:
      - ollama
      - vllm
      - comfyui
      - stt-whisper
      - tts-piper
      - qdrant

networks:
  default:
    name: ai-os
YAML

PASS "docker-compose.yml rewritten cleanly"

STEP "3) Validate compose syntax"
docker compose config >/dev/null
PASS "docker-compose.yml is valid"

STEP "4) Bring stack up"
docker compose up -d
PASS "Stack started"

STEP "5) Health checks"
curl -fsS http://localhost:8010/health >/dev/null && PASS "Router healthy" || FAIL "Router health failed"
curl -fsS http://localhost:8000/v1/models >/dev/null && PASS "vLLM responding" || FAIL "vLLM not responding"
curl -fsS http://localhost:8188/system_stats >/dev/null && PASS "ComfyUI responding" || FAIL "ComfyUI not responding"
curl -fsS http://localhost:6333/healthz >/dev/null && PASS "Qdrant responding" || FAIL "Qdrant not responding"
curl -fsS http://localhost:10200 >/dev/null && PASS "Piper port open" || WARN "Piper may not answer HTTP on root (port still open)"

STEP "6) Optional: if your router has memory endpoints, test them"
if curl -fsS http://localhost:8010/memory/health >/dev/null 2>&1; then
  PASS "Router memory endpoints detected"
  curl -fsS http://localhost:8010/memory/health | tee "$TESTDIR/phase3_memory_health.json" >/dev/null
  PASS "Saved $TESTDIR/phase3_memory_health.json"
else
  WARN "Router memory endpoints not found yet (that's OK). Phase 3 will add them next."
fi

STEP "7) Done"
PASS "Phase 3 foundation repaired: compose valid + qdrant restored"
echo "Artifacts: $TESTDIR"
