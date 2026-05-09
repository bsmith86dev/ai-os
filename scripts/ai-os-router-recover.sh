#!/usr/bin/env bash
set -Eeuo pipefail

PASS(){ echo -e "✅  $1"; }
WARN(){ echo -e "⚠️  $1"; }
FAIL(){ echo -e "❌  $1"; exit 1; }
STEP(){ echo -e "\n🔹 $1"; }

trap 'FAIL "Script aborted unexpectedly (line $LINENO)"' ERR

BASE="$HOME/ai-os"
cd "$BASE"

STEP "1) Router container status"
docker ps -a --filter "name=ai-router" --format "table {{.Names}}\t{{.Status}}\t{{.Ports}}" || true
RID="$(docker ps -aqf "name=ai-router" | head -n1 || true)"
[[ -n "${RID:-}" ]] || FAIL "ai-router container not found"

STEP "2) Last 200 lines of router logs (most important)"
docker logs --tail=200 ai-router || true

STEP "3) If router exited, inspect exit code"
STATUS="$(docker inspect -f '{{.State.Status}}' ai-router)"
EXITCODE="$(docker inspect -f '{{.State.ExitCode}}' ai-router)"
echo "state=$STATUS exitcode=$EXITCODE"
if [[ "$STATUS" != "running" ]]; then
  WARN "ai-router is not running. We'll fix by switching router to a baked image (no runtime pip installs)."
fi

STEP "4) Create a baked router image (ai-router:local)"
# Build a small image that already has deps installed + piper binary
cat > "$BASE/router/Dockerfile" <<'DOCKER'
FROM python:3.12-slim

# minimal OS deps
RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg curl ca-certificates \
  && rm -rf /var/lib/apt/lists/*

# python deps
RUN pip install --no-cache-dir \
    fastapi uvicorn httpx pydantic python-multipart \
    piper-tts

WORKDIR /app
COPY main.py /app/main.py

EXPOSE 8010
CMD ["uvicorn","main:app","--host","0.0.0.0","--port","8010"]
DOCKER

docker build -t ai-router:local "$BASE/router"
PASS "Built ai-router:local"

STEP "5) Patch docker-compose.yml to use ai-router:local"
python3 - <<'PY'
import pathlib, re
p = pathlib.Path.home()/ "ai-os"/"docker-compose.yml"
txt = p.read_text()

# replace router image
txt = re.sub(r'(?ms)router:\s*\n(.*?\n)\s*image:\s*.*?\n', lambda m: m.group(0).replace(re.search(r'(?m)^\s*image:.*$', m.group(0)).group(0), "    image: ai-router:local"), txt, count=1)

# remove the old "command:" block if present (we use CMD)
txt = re.sub(r'(?ms)(router:.*?\n)(\s*command:\s*>.*?\n)(\s*depends_on:)', r'\1\3', txt, count=1)

p.write_text(txt)
print("compose patched for baked router image")
PY
PASS "docker-compose.yml updated"

STEP "6) Recreate router cleanly"
docker compose up -d --force-recreate --no-deps router
sleep 3

STEP "7) Verify router is actually listening inside container"
docker exec -it ai-router sh -lc "python -V && ss -lntp | grep ':8010' || (echo 'NOT LISTENING' && exit 1)"
PASS "Router is listening on 8010 in-container"

STEP "8) Verify host can reach router /health"
curl -sf http://localhost:8010/health | cat
echo
PASS "Router /health OK"

echo -e "\n🎉 ROUTER RECOVERED"
