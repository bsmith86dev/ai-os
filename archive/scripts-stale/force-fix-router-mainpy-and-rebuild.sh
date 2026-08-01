#!/usr/bin/env bash
set -Eeuo pipefail
PASS(){ echo -e "✅  $1"; }
FAIL(){ echo -e "❌  $1"; exit 1; }
STEP(){ echo -e "\n🔹 $1"; }
trap 'FAIL "Aborted (line $LINENO). Last command: $BASH_COMMAND"' ERR

BASE="$HOME/ai-os"
ROUTER_DIR="$BASE/router"
cd "$BASE"
mkdir -p "$ROUTER_DIR"

STEP "1) Backup current host router/main.py"
ts="$(date +%Y%m%d_%H%M%S)"
if [[ -f "$ROUTER_DIR/main.py" ]]; then
  cp -a "$ROUTER_DIR/main.py" "$ROUTER_DIR/main.py.bak.$ts"
  PASS "Backed up -> router/main.py.bak.$ts"
else
  PASS "No existing router/main.py (creating fresh)"
fi

STEP "2) Write known-good router/main.py (memory endpoints + qdrant query compatibility)"
cat > "$ROUTER_DIR/main.py" <<'PY'
from __future__ import annotations

import os
import time
import uuid
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from qdrant_client import QdrantClient
from qdrant_client.http import models as qm


APP_NAME = "ai-os-router"
app = FastAPI(title=APP_NAME)

# --- ENV ---
QDRANT_URL = os.getenv("QDRANT_URL", "http://qdrant:6333")
QDRANT_COLLECTION = os.getenv("QDRANT_COLLECTION", "aios_memory")
EMBEDDING_DIM = int(os.getenv("EMBEDDING_DIM", "256"))

# deterministic hash embedding (stable smoke-tests, no downloads)
def _hash_embedding(text: str, dim: int = EMBEDDING_DIM) -> List[float]:
    h = 2166136261
    vec = [0.0] * dim
    for i, ch in enumerate(text.encode("utf-8", "ignore")):
        h ^= ch
        h = (h * 16777619) & 0xFFFFFFFF
        vec[i % dim] = ((h % 1000003) / 1000003.0)
    norm = sum(v*v for v in vec) ** 0.5
    if norm > 0:
        vec = [v / norm for v in vec]
    return vec

def _qdrant_client() -> QdrantClient:
    return QdrantClient(url=QDRANT_URL, timeout=30)

def _ensure_collection(q: QdrantClient, name: str, dim: int) -> None:
    try:
        existing = {c.name for c in q.get_collections().collections}
        if name in existing:
            return
    except Exception:
        pass
    q.create_collection(
        collection_name=name,
        vectors_config=qm.VectorParams(size=dim, distance=qm.Distance.COSINE),
    )

def _qdrant_query(q: QdrantClient, name: str, vec: List[float], top_k: int):
    # Newer client API
    if hasattr(q, "query_points"):
        res = q.query_points(
            collection_name=name,
            query=vec,
            limit=top_k,
            with_payload=True,
        )
        pts = getattr(res, "points", None)
        if pts is not None:
            return pts
        if isinstance(res, dict) and "result" in res:
            return res["result"]
        return res
    # Older client API
    if hasattr(q, "search"):
        return q.search(
            collection_name=name,
            query_vector=vec,
            limit=top_k,
            with_payload=True,
        )
    raise AttributeError("Qdrant client has neither query_points nor search()")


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


@app.get("/health")
def health() -> Dict[str, Any]:
    return {"ok": True, "service": APP_NAME, "qdrant_url": QDRANT_URL, "collection": QDRANT_COLLECTION}


@app.post("/memory/upsert", response_model=MemoryUpsertOut)
def memory_upsert(payload: MemoryUpsertIn) -> MemoryUpsertOut:
    q = _qdrant_client()
    _ensure_collection(q, QDRANT_COLLECTION, EMBEDDING_DIM)

    mem_id = payload.id or str(uuid.uuid4())
    vec = _hash_embedding(payload.text, EMBEDDING_DIM)

    q.upsert(
        collection_name=QDRANT_COLLECTION,
        points=[qm.PointStruct(
            id=mem_id,
            vector=vec,
            payload={"text": payload.text, "tags": payload.tags, "source": payload.source, "ts": int(time.time())},
        )],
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
        hid = str(getattr(h, "id", ""))
        score = float(getattr(h, "score", 0.0))
        pl = getattr(h, "payload", {}) or {}
        results.append(MemoryHit(
            id=hid,
            score=score,
            text=str(pl.get("text", "")),
            tags=list(pl.get("tags", []) or []),
            source=str(pl.get("source", "unknown")),
        ))
    return MemoryQueryOut(ok=True, results=results)
PY

STEP "3) Host compile-check (this catches indentation/syntax BEFORE Docker)"
python3 -m py_compile "$ROUTER_DIR/main.py"
PASS "Host router/main.py compiles clean"

STEP "4) Rebuild router image NO-CACHE + restart router"
docker compose build --no-cache router
docker compose up -d router
PASS "Router rebuilt + restarted"

STEP "5) Show first 60 lines of /app/main.py INSIDE container (prove what's running)"
docker exec -it ai-router sh -lc 'nl -ba /app/main.py | sed -n "1,80p"'

STEP "6) Health check"
curl -fsS http://localhost:8010/health >/dev/null
PASS "Router /health OK"

PASS "Router is sane again."
