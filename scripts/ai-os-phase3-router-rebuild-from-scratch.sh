#!/usr/bin/env bash
set -Eeuo pipefail

PASS(){ echo -e "✅  $1"; }
WARN(){ echo -e "⚠️  $1"; }
FAIL(){ echo -e "❌  $1"; exit 1; }
STEP(){ echo -e "\n🔹 $1"; }

trap 'FAIL "Aborted (line $LINENO). Last command: $BASH_COMMAND"' ERR

BASE="$HOME/ai-os"
ROUTER_DIR="$BASE/router"
TESTDIR="$BASE/data/shared/tests"
mkdir -p "$TESTDIR"
cd "$BASE"

need(){ command -v "$1" >/dev/null 2>&1 || FAIL "Missing command: $1"; }
need docker
need python3
need curl

STEP "1) Backup current router files (if present)"
mkdir -p "$ROUTER_DIR"
ts="$(date +%Y%m%d_%H%M%S)"
if [[ -f "$ROUTER_DIR/main.py" ]]; then
  cp -a "$ROUTER_DIR/main.py" "$ROUTER_DIR/main.py.bak.$ts"
  PASS "Backed up router/main.py -> main.py.bak.$ts"
else
  WARN "router/main.py not found (will create new)"
fi
if [[ -f "$ROUTER_DIR/requirements.txt" ]]; then
  cp -a "$ROUTER_DIR/requirements.txt" "$ROUTER_DIR/requirements.txt.bak.$ts"
  PASS "Backed up router/requirements.txt"
fi
if [[ -f "$ROUTER_DIR/Dockerfile" ]]; then
  cp -a "$ROUTER_DIR/Dockerfile" "$ROUTER_DIR/Dockerfile.bak.$ts"
  PASS "Backed up router/Dockerfile"
fi

STEP "2) Write router/requirements.txt (pinned-ish, stable)"
cat > "$ROUTER_DIR/requirements.txt" <<'REQ'
fastapi>=0.110
uvicorn[standard]>=0.27
httpx>=0.27
pydantic>=2.6
python-multipart>=0.0.9
qdrant-client>=1.7.0
REQ
PASS "router/requirements.txt written"

STEP "3) Write router/Dockerfile (baked deps, no runtime pip)"
cat > "$ROUTER_DIR/Dockerfile" <<'DOCKER'
FROM python:3.12-slim

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends ca-certificates curl && rm -rf /var/lib/apt/lists/*

COPY requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir -r /app/requirements.txt

COPY main.py /app/main.py

EXPOSE 8010
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8010"]
DOCKER
PASS "router/Dockerfile written"

STEP "4) Write router/main.py (clean, deterministic; fixes Qdrant query_points/search mismatch)"
cat > "$ROUTER_DIR/main.py" <<'PY'
from __future__ import annotations

import os
import time
import uuid
from typing import Any, Dict, List, Optional

import httpx
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

# Qdrant
from qdrant_client import QdrantClient
from qdrant_client.http import models as qm


APP_NAME = "ai-os-router"
app = FastAPI(title=APP_NAME)

# ---- ENV ----
VLLM_URL = os.getenv("VLLM_URL", "http://vllm:8000")
OLLAMA_URL = os.getenv("OLLAMA_URL", "http://ollama:11434")

COMFY_URL = os.getenv("COMFY_URL", "http://comfyui:3001")
TTS_URL = os.getenv("TTS_URL", "http://tts-piper:10200")

QDRANT_URL = os.getenv("QDRANT_URL", "http://qdrant:6333")
QDRANT_COLLECTION = os.getenv("QDRANT_COLLECTION", "aios_memory")

# Keep embeddings simple and deterministic (no HF downloads)
# This is NOT SOTA semantic embeddings; it is a stable hash-vector.
EMBEDDING_DIM = int(os.getenv("EMBEDDING_DIM", "256"))


# ---- MODELS ----
class MemoryUpsertIn(BaseModel):
    text: str
    tags: List[str] = Field(default_factory=list)
    source: str = "user"
    id: Optional[str] = None


class MemoryUpsertOut(BaseModel):
    ok: bool
    id: str


class MemoryQueryIn(BaseModel):
    query: str
    top_k: int = 5


class MemoryHit(BaseModel):
    id: str
    score: float
    text: str
    tags: List[str] = Field(default_factory=list)
    source: str = "unknown"


class MemoryQueryOut(BaseModel):
    ok: bool
    results: List[MemoryHit]


# ---- UTIL: deterministic "good enough for smoke tests" embedding ----
def _hash_embedding(text: str, dim: int = EMBEDDING_DIM) -> List[float]:
    # FNV-1a-ish rolling hash -> floats in [0,1)
    h = 2166136261
    vec = [0.0] * dim
    for i, ch in enumerate(text.encode("utf-8", "ignore")):
        h ^= ch
        h = (h * 16777619) & 0xFFFFFFFF
        vec[i % dim] = ((h % 1000003) / 1000003.0)
    # L2 normalize (avoid zero division)
    norm = sum(v * v for v in vec) ** 0.5
    if norm > 0:
        vec = [v / norm for v in vec]
    return vec


def _qdrant_client() -> QdrantClient:
    # QdrantClient can take full URL via `url=...`
    return QdrantClient(url=QDRANT_URL, timeout=30)


def _ensure_collection(q: QdrantClient, collection_name: str, dim: int) -> None:
    try:
        existing = {c.name for c in q.get_collections().collections}
        if collection_name in existing:
            return
    except Exception:
        # if list fails, try create anyway
        pass

    q.create_collection(
        collection_name=collection_name,
        vectors_config=qm.VectorParams(size=dim, distance=qm.Distance.COSINE),
    )


def _qdrant_query(q: QdrantClient, collection_name: str, query_vec: List[float], top_k: int):
    """
    Compatibility wrapper across qdrant-client versions:
      - Prefer query_points()
      - Fallback to search()
    Return iterable of points with (id, score, payload).
    """
    # Newer clients
    if hasattr(q, "query_points"):
        res = q.query_points(
            collection_name=collection_name,
            query=query_vec,
            limit=top_k,
            with_payload=True,
        )
        pts = getattr(res, "points", None)
        if pts is not None:
            return pts
        # Some versions may return dict-ish
        if isinstance(res, dict) and "result" in res:
            return res["result"]
        return res

    # Older clients
    if hasattr(q, "search"):
        return q.search(
            collection_name=collection_name,
            query_vector=query_vec,
            limit=top_k,
            with_payload=True,
        )

    raise AttributeError("Qdrant client has neither query_points nor search()")


# ---- HEALTH ----
@app.get("/health")
def health() -> Dict[str, Any]:
    return {
        "ok": True,
        "service": APP_NAME,
        "qdrant_url": QDRANT_URL,
        "collection": QDRANT_COLLECTION,
    }


# ---- MEMORY ----
@app.post("/memory/upsert", response_model=MemoryUpsertOut)
def memory_upsert(payload: MemoryUpsertIn) -> MemoryUpsertOut:
    q = _qdrant_client()
    _ensure_collection(q, QDRANT_COLLECTION, EMBEDDING_DIM)

    mem_id = payload.id or str(uuid.uuid4())
    vec = _hash_embedding(payload.text, EMBEDDING_DIM)

    q.upsert(
        collection_name=QDRANT_COLLECTION,
        points=[
            qm.PointStruct(
                id=mem_id,
                vector=vec,
                payload={
                    "text": payload.text,
                    "tags": payload.tags,
                    "source": payload.source,
                    "ts": int(time.time()),
                },
            )
        ],
    )

    return MemoryUpsertOut(ok=True, id=mem_id)


@app.post("/memory/query", response_model=MemoryQueryOut)
def memory_query(payload: MemoryQueryIn) -> MemoryQueryOut:
    q = _qdrant_client()
    _ensure_collection(q, QDRANT_COLLECTION, EMBEDDING_DIM)

    qvec = _hash_embedding(payload.query, EMBEDDING_DIM)
    top_k = max(1, min(int(payload.top_k), 50))

    try:
        hits = _qdrant_query(q, QDRANT_COLLECTION, qvec, top_k)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"qdrant query failed: {e}")

    results: List[MemoryHit] = []
    for h in hits:
        # qdrant-client returns ScoredPoint with .id .score .payload
        hid = str(getattr(h, "id", ""))
        score = float(getattr(h, "score", 0.0))
        payload_obj = getattr(h, "payload", {}) or {}
        results.append(
            MemoryHit(
                id=hid,
                score=score,
                text=str(payload_obj.get("text", "")),
                tags=list(payload_obj.get("tags", []) or []),
                source=str(payload_obj.get("source", "unknown")),
            )
        )

    return MemoryQueryOut(ok=True, results=results)


PY
PASS "router/main.py written"

STEP "5) Host-side compile check (prevents shipping broken code)"
python3 -m py_compile "$ROUTER_DIR/main.py"
PASS "router/main.py compiles"

STEP "6) Patch docker-compose.yml router to use baked image ai-os-router:phase3 and build context"
[[ -f "$BASE/docker-compose.yml" ]] || FAIL "Missing $BASE/docker-compose.yml"

python3 - <<'PY'
from pathlib import Path
import re

p = Path.home() / "ai-os" / "docker-compose.yml"
s = p.read_text()

# Ensure router uses build context + a stable image tag
# If router service exists, we patch its block conservatively.
m = re.search(r"(?ms)^\s*router:\s*\n(.*?)(?=^\s*\w+:\s*\n|\Z)", s)
if not m:
    raise SystemExit("Could not find router: service in docker-compose.yml")

block = m.group(0)

# Remove any old 'command: bash -lc "pip install ... && uvicorn ..."' if present
block = re.sub(r'(?ms)^\s*command:\s*>.*?(?=^\s*\w+:\s|\Z)', '', block)

# Remove old image line if present
block = re.sub(r'(?m)^\s*image:\s*.*\n', '', block)

# Insert build + image at top of router block (after "router:")
lines = block.splitlines(True)
out = []
inserted = False
for i, line in enumerate(lines):
    out.append(line)
    if not inserted and line.strip() == "router:":
        out.append("    build:\n")
        out.append("      context: ./router\n")
        out.append("    image: ai-os-router:phase3\n")
        inserted = True

block2 = "".join(out)

# Ensure ports + env still exist; we don't delete them.
s2 = s[:m.start()] + block2 + s[m.end():]
p.write_text(s2)
print("patched")
PY

PASS "docker-compose.yml patched for baked router"

STEP "7) Rebuild router image + restart router (and keep rest running)"
docker compose build router
docker compose up -d router
PASS "Router rebuilt + restarted"

STEP "8) Wait for router health"
for i in $(seq 1 45); do
  if curl -fsS http://localhost:8010/health >/dev/null 2>&1; then
    PASS "Router /health OK"
    break
  fi
  sleep 1
  if [[ "$i" == "45" ]]; then
    docker logs --tail=160 ai-router || true
    FAIL "Router did not become healthy"
  fi
done

STEP "9) Memory smoke test (upsert + query)"
up_body="$TESTDIR/phase3_upsert_body.json"
q_body="$TESTDIR/phase3_query_body.json"

curl -sS --max-time 60 -o "$up_body" \
  -H "Content-Type: application/json" \
  -d '{"text":"Phase3 memory entry: neon server room note","tags":["phase3"],"source":"rebuild-script"}' \
  http://localhost:8010/memory/upsert

MEM_ID="$(python3 - <<PY
import json
j=json.load(open("$up_body","r"))
assert j.get("ok") is True, j
assert j.get("id"), j
print(j["id"])
PY
)"
PASS "Upsert OK (id=$MEM_ID)"

curl -sS --max-time 60 -o "$q_body" \
  -H "Content-Type: application/json" \
  -d '{"query":"neon server room note","top_k":5}' \
  http://localhost:8010/memory/query

python3 - <<PY
import json
j=json.load(open("$q_body","r"))
assert j.get("ok") is True, j
res=j.get("results") or []
assert isinstance(res, list) and len(res)>0, j
texts=" ".join([r.get("text","") for r in res if isinstance(r,dict)])
assert "neon server room note" in texts, (texts, j)
print("query-ok")
PY

PASS "Query OK (results contain inserted text)"

PASS "PHASE 3 MEMORY: VERIFIED end-to-end"
echo "Artifacts: $TESTDIR (phase3_upsert_body.json, phase3_query_body.json)"
