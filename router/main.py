from __future__ import annotations

import os, time, uuid, json
from typing import Any, Dict, List, Optional

import httpx
from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel, Field

from qdrant_client import QdrantClient
from qdrant_client.http import models as qm


# -------------------------
# Config
# -------------------------
SERVICE_NAME = "ai-os-router"
QDRANT_URL = os.getenv("QDRANT_URL") or f"http://{os.getenv('QDRANT_HOST','qdrant')}:{os.getenv('QDRANT_PORT','6333')}"
QDRANT_COLLECTION = os.getenv("QDRANT_COLLECTION", "memories_384")
EMBEDDING_DIM = int(os.getenv("EMBEDDING_DIM", "384"))

# vLLM OpenAI-compatible endpoint (your stack exposes vllm on 8000 internally)
VLLM_URL = os.getenv("VLLM_URL", "http://vllm:8000")
VLLM_CHAT_COMPL = f"{VLLM_URL}/v1/chat/completions"
VLLM_MODELS = f"{VLLM_URL}/v1/models"
VLLM_MODEL = os.getenv("VLLM_MODEL", "")  # optional; we can auto-pick

# Memory UX options
MEMORY_SECTION_TITLE = os.getenv("MEMORY_SECTION_TITLE", "Relevant memory")
MEMORY_DISABLE_PREFIX = os.getenv("MEMORY_DISABLE_PREFIX", "/nomem")  # user can start message with this to disable memory

app = FastAPI(title=SERVICE_NAME)


# -------------------------
# Models (your existing contracts)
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
    want_image: bool = False
    want_audio: bool = False


class ChatOut(BaseModel):
    ok: bool
    response: str
    memory_used: bool = False
    memory_hits: int = 0


# -------------------------
# OpenAI-compatible minimal models
# -------------------------
class OA_Model(BaseModel):
    id: str
    object: str = "model"
    created: int = Field(default_factory=lambda: int(time.time()))
    owned_by: str = "ai-os-router"


class OA_ModelList(BaseModel):
    object: str = "list"
    data: List[OA_Model]


# -------------------------
# Simple deterministic embedding (keeps working without extra model deps)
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
# Helpers
# -------------------------
async def _pick_model(client: httpx.AsyncClient) -> str:
    if VLLM_MODEL:
        return VLLM_MODEL
    r = await client.get(VLLM_MODELS, timeout=10.0)
    r.raise_for_status()
    data = r.json()
    items = data.get("data", [])
    if not items:
        return ""
    return items[0].get("id", "")


def _build_memory_block(mem_hits: List[MemoryHit]) -> str:
    if not mem_hits:
        return ""
    bullets = "\n".join([f"- {h.text}" for h in mem_hits if h.text])
    # OpenWebUI renders markdown well; <details> is perfect UX.
    return f"\n\n<details><summary>{MEMORY_SECTION_TITLE} ({len(mem_hits)})</summary>\n\n{bullets}\n\n</details>\n"


def _memory_lookup(query: str, top_k: int) -> List[MemoryHit]:
    q = QdrantClient(url=QDRANT_URL)
    _ensure_collection(q, QDRANT_COLLECTION, EMBEDDING_DIM)
    vec = _hash_embedding(query)
    hits = _qdrant_query(q, QDRANT_COLLECTION, vec, limit=top_k)

    out: List[MemoryHit] = []
    for h in hits:
        out.append(
            MemoryHit(
                id=_hit_id(h),
                score=_hit_score(h),
                text=_hit_payload_text(h),
                tags=[],
                source="qdrant",
            )
        )
    return out


# -------------------------
# Existing endpoints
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
    hits = _memory_lookup(inp.query, inp.top_k)
    return MemoryQueryOut(ok=True, results=hits)


@app.post("/chat", response_model=ChatOut)
async def chat(inp: ChatIn):
    msg = inp.message or ""
    use_mem = inp.use_memory and not msg.strip().startswith(MEMORY_DISABLE_PREFIX)

    mem_hits = []
    mem_block = ""
    if use_mem:
        try:
            mem_hits = _memory_lookup(msg, inp.top_k)
            mem_block = _build_memory_block(mem_hits)
        except Exception:
            mem_hits = []
            mem_block = ""

    async with httpx.AsyncClient() as client:
        model = await _pick_model(client)
        payload = {
            "model": model,
            "messages": [
                {"role": "system", "content": inp.system},
                {"role": "user", "content": msg + mem_block},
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

    return ChatOut(ok=True, response=text, memory_used=bool(use_mem), memory_hits=len(mem_hits))


# -------------------------
# NEW: OpenAI-compatible endpoints for OpenWebUI
# -------------------------
@app.get("/v1/models", response_model=OA_ModelList)
async def oa_models():
    async with httpx.AsyncClient() as client:
        model = await _pick_model(client)
    # Expose the underlying vLLM model id so OpenWebUI can select it
    if not model:
        model = "unknown"
    return OA_ModelList(data=[OA_Model(id=model)])


@app.post("/v1/chat/completions")
async def oa_chat_completions(req: Request):
    """
    Minimal OpenAI-compatible chat/completions endpoint.
    - Reads messages[]
    - Injects memory into the latest user message (unless /nomem prefix)
    - Forwards to vLLM's /v1/chat/completions
    """
    body = await req.json()
    messages = body.get("messages", [])
    if not isinstance(messages, list) or not messages:
        raise HTTPException(status_code=400, detail="messages[] required")

    # Find last user message content (OpenWebUI sends a conversation)
    last_user_idx = None
    for i in range(len(messages) - 1, -1, -1):
        if messages[i].get("role") == "user":
            last_user_idx = i
            break

    if last_user_idx is None:
        last_user_idx = len(messages) - 1

    user_text = str(messages[last_user_idx].get("content", "") or "")
    use_mem = not user_text.strip().startswith(MEMORY_DISABLE_PREFIX)

    if use_mem:
        try:
            hits = _memory_lookup(user_text, top_k=int(body.get("top_k", 4)))
            mem_block = _build_memory_block(hits)
            # Inject memory right into the user's last message
            messages[last_user_idx]["content"] = user_text + mem_block
        except Exception:
            pass

    async with httpx.AsyncClient() as client:
        model = body.get("model") or await _pick_model(client)
        forward = dict(body)
        forward["model"] = model
        forward["messages"] = messages

        r = await client.post(VLLM_CHAT_COMPL, json=forward, timeout=180.0)
        if r.status_code >= 400:
            raise HTTPException(status_code=502, detail=f"vLLM error {r.status_code}: {r.text[:300]}")
        return r.json()
