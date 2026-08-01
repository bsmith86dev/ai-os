#!/usr/bin/env bash
set -Eeuo pipefail

PASS(){ echo -e "✅  $1"; }
WARN(){ echo -e "⚠️  $1"; }
FAIL(){ echo -e "❌  $1"; exit 1; }
STEP(){ echo -e "\n🔹 $1"; }

trap 'FAIL "Aborted (line $LINENO). Last command: $BASH_COMMAND"' ERR

BASE="$HOME/ai-os"
cd "$BASE"

need(){ command -v "$1" >/dev/null 2>&1 || FAIL "Missing command: $1"; }
need docker
need curl
need python3

TESTDIR="$BASE/data/shared/tests"
mkdir -p "$TESTDIR"

STEP "0) Backup compose"
cp -a docker-compose.yml "docker-compose.yml.bak.$(date +%Y%m%d_%H%M%S)"
PASS "Backed up docker-compose.yml"

STEP "1) Ensure qdrant service exists in docker-compose.yml"
python3 - <<'PY'
from pathlib import Path
import re

p = Path.home()/"ai-os"/"docker-compose.yml"
s = p.read_text()

# quick check
if re.search(r'^\s*qdrant:\s*$', s, flags=re.M):
    print("qdrant already present")
    raise SystemExit(0)

# inject qdrant after "services:" line (simple, deterministic)
needle = "services:\n"
if needle not in s:
    raise SystemExit("compose missing 'services:'")

qdrant_block = """services:
  qdrant:
    image: qdrant/qdrant:latest
    container_name: ai-qdrant
    restart: unless-stopped
    ports:
      - "6333:6333"
    volumes:
      - ./data/qdrant:/qdrant/storage

"""
s = s.replace("services:\n", qdrant_block, 1)
p.write_text(s)
print("qdrant injected")
PY
PASS "qdrant ensured"

STEP "2) Patch router service: set QDRANT_URL + COLLECTION and depends_on qdrant"
python3 - <<'PY'
from pathlib import Path
import re

p = Path.home()/"ai-os"/"docker-compose.yml"
s = p.read_text()

# Ensure router env has QDRANT_URL and MEMORY_COLLECTION
def ensure_env(env_block: str) -> str:
    lines = env_block.splitlines()
    have_q = any("QDRANT_URL=" in ln for ln in lines)
    have_c = any("MEMORY_COLLECTION=" in ln for ln in lines)
    out = []
    for ln in lines:
        out.append(ln)
    # append at end (keep yaml list style)
    if not have_q:
        out.append('      - QDRANT_URL=http://qdrant:6333')
    if not have_c:
        out.append('      - MEMORY_COLLECTION=aios_memory')
    return "\n".join(out) + ("\n" if env_block.endswith("\n") else "")

# Patch router env list
s2 = re.sub(
    r'(router:\n(?:.*\n)*?\s*environment:\n)(?P<env>(?:\s*-\s*[^\n]*\n)+)',
    lambda m: m.group(1) + ensure_env(m.group("env")),
    s,
    flags=re.M
)

# Ensure depends_on contains qdrant
# If depends_on exists, add qdrant; else insert depends_on block.
if "router:" not in s2:
    raise SystemExit("router service not found in compose")

if re.search(r'router:\n(?:.*\n)*?\s*depends_on:\n', s2, flags=re.M):
    # add qdrant item if missing
    if not re.search(r'^\s*-\s*qdrant\s*$', s2, flags=re.M):
        s2 = re.sub(
            r'(\s*depends_on:\n)',
            r'\1      - qdrant\n',
            s2,
            count=1
        )
else:
    # insert depends_on near end of router block (before networks or end). Best-effort:
    s2 = re.sub(
        r'(router:\n(?:.*\n)*?\s*depends_on:\n(?:\s*-\s*[^\n]+\n)*)',
        r'\1',
        s2,
        flags=re.M
    )
    # Insert after router command line if present, else after router env
    if "depends_on" not in s2.split("router:",1)[1]:
        s2 = re.sub(
            r'(router:\n(?:.*\n)*?\s*environment:\n(?:\s*-\s*[^\n]*\n)+)',
            r'\1    depends_on:\n      - qdrant\n',
            s2,
            count=1,
            flags=re.M
        )

p.write_text(s2)
print("router patched")
PY
PASS "router patched for qdrant env + depends_on"

STEP "3) Write router/main.py with memory endpoints (Qdrant + local embeddings)"
mkdir -p "$BASE/router"
cp -a "$BASE/router/main.py" "$BASE/router/main.py.bak.$(date +%Y%m%d_%H%M%S)" 2>/dev/null || true

cat > "$BASE/router/main.py" <<'PY'
from fastapi import FastAPI
from pydantic import BaseModel, Field
import os, uuid, time
import httpx

from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams, PointStruct

from fastembed import TextEmbedding

OLLAMA_URL = os.getenv("OLLAMA_URL", "http://ollama:11434")
VLLM_URL   = os.getenv("VLLM_URL",   "http://vllm:8000")
COMFY_URL  = os.getenv("COMFY_URL",  "http://comfyui:3001")
STT_URL    = os.getenv("STT_URL",    "http://stt-whisper:9000")
TTS_URL    = os.getenv("TTS_URL",    "http://tts-piper:10200")

QDRANT_URL = os.getenv("QDRANT_URL", "http://qdrant:6333")
MEMORY_COLLECTION = os.getenv("MEMORY_COLLECTION", "aios_memory")

app = FastAPI(title="AI-OS Local Router (Phase 3: Memory)")

# ---- Core clients ----
qdrant = QdrantClient(url=QDRANT_URL)
embedder = TextEmbedding(model_name="BAAI/bge-small-en-v1.5")  # fast, solid general embedding

def ensure_collection():
    # Determine vector size by embedding one token
    dim = len(next(embedder.embed(["dimension_probe"])))
    existing = [c.name for c in qdrant.get_collections().collections]
    if MEMORY_COLLECTION not in existing:
        qdrant.create_collection(
            collection_name=MEMORY_COLLECTION,
            vectors_config=VectorParams(size=dim, distance=Distance.COSINE),
        )

@app.on_event("startup")
def _startup():
    ensure_collection()

# ---- LLM endpoint (already working) ----
class ChatReq(BaseModel):
    provider: str = "vllm"        # "vllm" or "ollama"
    model: str = "qwen2.5-coder"
    prompt: str
    temperature: float = 0.2

@app.get("/health")
def health():
    return {"ok": True}

@app.post("/text/chat")
async def chat(req: ChatReq):
    if req.provider.lower() == "ollama":
        async with httpx.AsyncClient(timeout=180) as client:
            r = await client.post(f"{OLLAMA_URL}/api/generate", json={
                "model": req.model,
                "prompt": req.prompt,
                "stream": False,
                "options": {"temperature": req.temperature},
            })
            r.raise_for_status()
            data = r.json()
            return {"text": data.get("response","")}
    else:
        async with httpx.AsyncClient(timeout=180) as client:
            r = await client.post(f"{VLLM_URL}/v1/chat/completions", json={
                "model": req.model,
                "messages":[{"role":"user","content":req.prompt}],
                "temperature": req.temperature
            })
            r.raise_for_status()
            data = r.json()
            return {"text": data["choices"][0]["message"]["content"]}

# ---- Memory API ----
class MemoryUpsertReq(BaseModel):
    text: str = Field(..., min_length=1)
    tags: list[str] = Field(default_factory=list)
    source: str | None = None

class MemoryQueryReq(BaseModel):
    query: str = Field(..., min_length=1)
    top_k: int = 5

@app.post("/memory/upsert")
def memory_upsert(req: MemoryUpsertReq):
    ensure_collection()
    vec = list(next(embedder.embed([req.text])))
    pid = str(uuid.uuid4())
    payload = {
        "text": req.text,
        "tags": req.tags,
        "source": req.source,
        "ts": int(time.time()),
    }
    qdrant.upsert(
        collection_name=MEMORY_COLLECTION,
        points=[PointStruct(id=pid, vector=vec, payload=payload)],
    )
    return {"ok": True, "id": pid}

@app.post("/memory/query")
def memory_query(req: MemoryQueryReq):
    ensure_collection()
    qvec = list(next(embedder.embed([req.query])))
    hits = qdrant.search(
        collection_name=MEMORY_COLLECTION,
        query_vector=qvec,
        limit=max(1, min(req.top_k, 20)),
        with_payload=True,
    )
    results = []
    for h in hits:
        pl = h.payload or {}
        results.append({
            "id": str(h.id),
            "score": float(h.score),
            "text": pl.get("text",""),
            "tags": pl.get("tags", []),
            "source": pl.get("source"),
            "ts": pl.get("ts"),
        })
    return {"ok": True, "results": results}
PY
PASS "router/main.py written"

STEP "4) Bake router image (stable deps, no runtime pip)"
cat > "$BASE/router/requirements.txt" <<'REQ'
fastapi
uvicorn
httpx
pydantic
python-multipart
qdrant-client
fastembed
REQ

cat > "$BASE/router/Dockerfile" <<'DOCKER'
FROM python:3.12-slim
WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends ca-certificates curl && rm -rf /var/lib/apt/lists/*
COPY requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir -r /app/requirements.txt
COPY main.py /app/main.py
EXPOSE 8010
CMD ["uvicorn","main:app","--host","0.0.0.0","--port","8010"]
DOCKER

docker build -t ai-os-router:phase3 "$BASE/router" >/dev/null
PASS "Built ai-os-router:phase3"

STEP "5) Point compose router to baked image (and remove runtime pip command if present)"
python3 - <<'PY'
from pathlib import Path
import re
p = Path.home()/"ai-os"/"docker-compose.yml"
s = p.read_text()

# replace router image line
s = re.sub(r'(\s*router:\n(?:.*\n)*?\s*)image:\s*[^\n]+',
           r'\1image: ai-os-router:phase3',
           s, flags=re.M)

# remove router command if it's the old pip install + uvicorn boot
s = re.sub(r'(\s*router:\n(?:.*\n)*?)\s*command:\s*>[^\n]*(?:\n\s+.+)*',
           r'\1', s, flags=re.M)

# ensure working_dir not required for baked image; keep volumes ok
p.write_text(s)
print("compose router image patched")
PY
PASS "docker-compose.yml updated for baked router"

STEP "6) Restart stack (qdrant + router) and keep others running"
docker compose up -d qdrant router >/dev/null
PASS "qdrant + router up"

STEP "7) Health checks"
curl -fsS http://localhost:8010/health >/dev/null && PASS "Router healthy" || FAIL "Router health failed"
curl -fsS http://localhost:6333/collections >/dev/null && PASS "Qdrant reachable" || FAIL "Qdrant not reachable"

STEP "8) Memory contract test (upsert + query)"
UP="$(curl -fsS http://localhost:8010/memory/upsert \
  -H "Content-Type: application/json" \
  -d '{"text":"TechinB likes building a local multimodal AI system with vLLM + ComfyUI + Qdrant.","tags":["ai-os","memory"],"source":"phase3-test"}')"
echo "$UP" > "$TESTDIR/phase3_memory_upsert.json"
python3 - <<'PY'
import json,sys
p="~/ai-os/data/shared/tests/phase3_memory_upsert.json"
import os
p=os.path.expanduser(p)
j=json.load(open(p))
assert j.get("ok") is True
assert j.get("id")
print("ok")
PY
PASS "Upsert OK (saved phase3_memory_upsert.json)"

Q="$(curl -fsS http://localhost:8010/memory/query \
  -H "Content-Type: application/json" \
  -d '{"query":"What does TechinB like building?","top_k":5}')"
echo "$Q" > "$TESTDIR/phase3_memory_query.json"
python3 - <<'PY'
import json,os
p=os.path.expanduser("~/ai-os/data/shared/tests/phase3_memory_query.json")
j=json.load(open(p))
assert j.get("ok") is True
res=j.get("results") or []
assert len(res) >= 1
print("top:", res[0].get("text","")[:120])
PY
PASS "Query OK (saved phase3_memory_query.json)"

STEP "9) Done"
PASS "PHASE 3 MEMORY FOUNDATION COMPLETE"
echo "Artifacts: $TESTDIR/phase3_memory_upsert.json and phase3_memory_query.json"
