#!/usr/bin/env bash
set -Eeuo pipefail
PASS(){ echo -e "✅  $1"; }
FAIL(){ echo -e "❌  $1"; exit 1; }
STEP(){ echo -e "\n🔹 $1"; }
trap 'FAIL "Aborted (line $LINENO). Last command: $BASH_COMMAND"' ERR

BASE="$HOME/ai-os"
ROUTER_DIR="$BASE/router"
COMPOSE="$BASE/docker-compose.yml"
cd "$BASE"
mkdir -p "$ROUTER_DIR"

STEP "1) Backup router/main.py"
ts="$(date +%Y%m%d_%H%M%S)"
if [[ -f "$ROUTER_DIR/main.py" ]]; then
  cp -a "$ROUTER_DIR/main.py" "$ROUTER_DIR/main.py.bak.$ts"
  PASS "Backed up -> router/main.py.bak.$ts"
else
  PASS "No existing router/main.py to backup"
fi

STEP "2) Write router/main.py with /chat + memory (keeps your Phase3 memory working)"
cat > "$ROUTER_DIR/main.py" <<'PY'
from __future__ import annotations

import os, time, uuid, json
from typing import Any, Dict, List, Optional

import httpx
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from qdrant_client import QdrantClient
from qdrant_client.http import models as qm


# -------------------------
# Config
# -------------------------
SERVICE_NAME = "ai-os-router"
QDRANT_URL = os.getenv("QDRANT_URL") or f"http://{os.getenv('QDRANT_HOST','qdrant')}:{os.getenv('QDRANT_PORT','6333')}"
QDRANT_COLLECTION = os.getenv("QDRANT_COLLECTION", "memories")
EMBEDDING_DIM = int(os.getenv("EMBEDDING_DIM", "384"))

# vLLM OpenAI-compatible endpoint (your stack exposes vllm on 8000 internally)
VLLM_URL = os.getenv("VLLM_URL", "http://vllm:8000")
VLLM_CHAT_COMPL = f"{VLLM_URL}/v1/chat/completions"
VLLM_MODEL = os.getenv("VLLM_MODEL", "")  # optional; we can auto-pick

app = FastAPI(title=SERVICE_NAME)


# -------------------------
# Models
# -------------------------
class HealthOut(BaseModel):
    ok: bool
    service: str
    qdrant_url: str
    collection: str


class MemoryUpsertIn(BaseModel):
    text: str
    tags: List[str] = Field(default_factory=list)
    source: str = "unknown"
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


class ChatIn(BaseModel):
    message: str
    use_memory: bool = True
    top_k: int = 4
    system: str = "You are a helpful local AI assistant."
    # optional future hooks
    want_image: bool = False
    want_audio: bool = False


class ChatOut(BaseModel):
    ok: bool
    response: str
    memory_used: bool = False
    memory_hits: int = 0


# -------------------------
# Simple deterministic embedding (keeps Phase3 working without extra model deps)
# -------------------------
def _hash_embedding(text: str, dim: int = EMBEDDING_DIM) -> List[float]:
    h = 2166136261
    vec = [0.0] * dim
    for i, ch in enumerate(text.encode("utf-8", "ignore")):
        h ^= ch
        h = (h * 16777619) & 0xFFFFFFFF
        vec[i % dim] = ((h % 1000003) / 1000003.0)
    norm = sum(v * v for v in vec) ** 0.5
    if norm > 0:
        vec = [v / norm for v in vec]
    return vec


def _ensure_collection(q: QdrantClient, name: str, dim: int) -> None:
    cols = {c.name for c in q.get_collections().collections}
    if name in cols:
        return
    q.create_collection(
        collection_name=name,
        vectors_config=qm.VectorParams(size=dim, distance=qm.Distance.COSINE),
    )


def _qdrant_query(q: QdrantClient, collection: str, vector: List[float], limit: int) -> List[Any]:
    # qdrant-client versions differ; handle both
    if hasattr(q, "query_points"):
        res = q.query_points(
            collection_name=collection,
            query=vector,
            limit=limit,
            with_payload=True,
        )
        pts = getattr(res, "points", None)
        if pts is not None:
            return pts
        if isinstance(res, dict) and "result" in res:
            return res["result"]
        return res
    # older API
    if hasattr(q, "search"):
        return q.search(
            collection_name=collection,
            query_vector=vector,
            limit=limit,
            with_payload=True,
        )
    raise AttributeError("Qdrant client has neither query_points nor search")


def _hit_payload_text(hit: Any) -> str:
    payload = getattr(hit, "payload", None)
    if isinstance(payload, dict):
        return str(payload.get("text", ""))
    if isinstance(hit, dict):
        return str(hit.get("payload", {}).get("text", ""))
    return ""


def _hit_payload_tags(hit: Any) -> List[str]:
    payload = getattr(hit, "payload", None)
    if isinstance(payload, dict):
        return list(payload.get("tags", []) or [])
    if isinstance(hit, dict):
        return list(hit.get("payload", {}).get("tags", []) or [])
    return []


def _hit_payload_source(hit: Any) -> str:
    payload = getattr(hit, "payload", None)
    if isinstance(payload, dict):
        return str(payload.get("source", "unknown"))
    if isinstance(hit, dict):
        return str(hit.get("payload", {}).get("source", "unknown"))
    return "unknown"


def _hit_id(hit: Any) -> str:
    _id = getattr(hit, "id", None)
    if _id is not None:
        return str(_id)
    if isinstance(hit, dict):
        return str(hit.get("id", ""))
    return ""


def _hit_score(hit: Any) -> float:
    sc = getattr(hit, "score", None)
    if sc is not None:
        return float(sc)
    if isinstance(hit, dict):
        return float(hit.get("score", 0.0))
    return 0.0


# -------------------------
# Endpoints
# -------------------------
@app.get("/health", response_model=HealthOut)
def health():
    return HealthOut(ok=True, service=SERVICE_NAME, qdrant_url=QDRANT_URL, collection=QDRANT_COLLECTION)


@app.post("/memory/upsert", response_model=MemoryUpsertOut)
def memory_upsert(inp: MemoryUpsertIn):
    q = QdrantClient(url=QDRANT_URL)
    _ensure_collection(q, QDRANT_COLLECTION, EMBEDDING_DIM)

    mem_id = inp.id or str(uuid.uuid4())
    vec = _hash_embedding(inp.text)

    q.upsert(
        collection_name=QDRANT_COLLECTION,
        points=[
            qm.PointStruct(
                id=mem_id,
                vector=vec,
                payload={"text": inp.text, "tags": inp.tags, "source": inp.source, "ts": int(time.time())},
            )
        ],
    )
    return MemoryUpsertOut(ok=True, id=mem_id)


@app.post("/memory/query", response_model=MemoryQueryOut)
def memory_query(inp: MemoryQueryIn):
    q = QdrantClient(url=QDRANT_URL)
    _ensure_collection(q, QDRANT_COLLECTION, EMBEDDING_DIM)

    vec = _hash_embedding(inp.query)
    hits = _qdrant_query(q, QDRANT_COLLECTION, vec, limit=inp.top_k)

    out: List[MemoryHit] = []
    for h in hits:
        out.append(
            MemoryHit(
                id=_hit_id(h),
                score=_hit_score(h),
                text=_hit_payload_text(h),
                tags=_hit_payload_tags(h),
                source=_hit_payload_source(h),
            )
        )
    return MemoryQueryOut(ok=True, results=out)


async def _pick_model(client: httpx.AsyncClient) -> str:
    if VLLM_MODEL:
        return VLLM_MODEL
    r = await client.get(f"{VLLM_URL}/v1/models", timeout=10.0)
    r.raise_for_status()
    data = r.json()
    items = data.get("data", [])
    if not items:
        return ""
    return items[0].get("id", "")


@app.post("/chat", response_model=ChatOut)
async def chat(inp: ChatIn):
    # build context from memory
    mem_text = ""
    mem_hits = 0
    if inp.use_memory:
        try:
            mq = memory_query(MemoryQueryIn(query=inp.message, top_k=inp.top_k))
            mem_hits = len(mq.results)
            if mem_hits:
                bullets = "\n".join([f"- {h.text}" for h in mq.results if h.text])
                mem_text = f"\n\nRelevant memory:\n{bullets}\n"
        except Exception:
            # memory should never block chat
            mem_text = ""
            mem_hits = 0

    async with httpx.AsyncClient() as client:
        model = await _pick_model(client)
        payload = {
            "model": model,
            "messages": [
                {"role": "system", "content": inp.system},
                {"role": "user", "content": inp.message + mem_text},
            ],
            "temperature": 0.4,
        }
        r = await client.post(VLLM_CHAT_COMPL, json=payload, timeout=120.0)
        if r.status_code >= 400:
            raise HTTPException(status_code=502, detail=f"vLLM error {r.status_code}: {r.text[:300]}")
        data = r.json()
        try:
            text = data["choices"][0]["message"]["content"]
        except Exception:
            text = json.dumps(data)[:800]

    return ChatOut(ok=True, response=text, memory_used=bool(inp.use_memory), memory_hits=mem_hits)
PY

STEP "3) Host compile-check"
python3 -m py_compile "$ROUTER_DIR/main.py"
PASS "router/main.py compiles"

STEP "4) Rebuild router image + restart router"
docker compose build --no-cache router
docker compose up -d router

STEP "5) Verify /health and /openapi.json quickly"
curl -fsS --max-time 5 http://localhost:8010/health >/dev/null && PASS "/health OK" || FAIL "/health failed"
curl -fsS --max-time 5 http://localhost:8010/openapi.json | head -c 80 >/dev/null && PASS "/openapi.json returns bytes" || FAIL "/openapi.json failed"

STEP "6) Verify /chat exists"
code="$(curl -sS -o /tmp/chat_probe.json -w "%{http_code}" -H "Content-Type: application/json" http://localhost:8010/chat -d '{"message":"ping"}' || true)"
echo "HTTP $code"
cat /tmp/chat_probe.json || true
[[ "$code" == "200" ]] && PASS "/chat OK" || FAIL "/chat not OK (HTTP $code). Check: docker logs --tail=200 ai-router"
