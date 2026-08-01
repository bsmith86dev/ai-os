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
mkdir -p "$ROUTER_DIR" "$TESTDIR"
cd "$BASE"

need(){ command -v "$1" >/dev/null 2>&1 || FAIL "Missing command: $1"; }
need docker
need python3
need curl

ts="$(date +%Y%m%d_%H%M%S)"

STEP "1) Backup current router/main.py"
if [[ -f "$ROUTER_DIR/main.py" ]]; then
  cp -a "$ROUTER_DIR/main.py" "$ROUTER_DIR/main.py.bak.$ts"
  PASS "Backed up -> router/main.py.bak.$ts"
else
  PASS "No existing router/main.py (creating fresh)"
fi

STEP "2) Write Phase 4 router/main.py (agent /chat + tools)"
cat > "$ROUTER_DIR/main.py" <<'PY'
from __future__ import annotations

import os
import json
import time
import uuid
import base64
import shutil
import asyncio
from pathlib import Path
from typing import Any, Dict, List, Optional

import httpx
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, Field

# Optional Qdrant (memory)
try:
    from qdrant_client import QdrantClient
    from qdrant_client.http.models import Distance, VectorParams, PointStruct
except Exception:
    QdrantClient = None  # type: ignore

# Optional Piper TTS
try:
    from piper.voice import PiperVoice
except Exception:
    PiperVoice = None  # type: ignore

APP_NAME = "ai-os-router"

# ----- ENV / DEFAULTS -----
VLLM_URL   = os.environ.get("VLLM_URL", "http://vllm:8000")
COMFY_URL  = os.environ.get("COMFY_URL", "http://comfyui:3001")
QDRANT_URL = os.environ.get("QDRANT_URL", "http://qdrant:6333")
MEM_COLLECTION = os.environ.get("MEM_COLLECTION", "memories")
EMBEDDING_DIM = int(os.environ.get("EMBEDDING_DIM", "256"))

# Piper voice model directory (you already downloaded earlier)
PIPER_DIR = Path(os.environ.get("PIPER_DIR", "/data/shared/piper"))
# We’ll pick the first .onnx in that folder unless explicitly provided
PIPER_MODEL = os.environ.get("PIPER_MODEL", "")

DATA_DIR = Path(os.environ.get("DATA_DIR", "/data/shared"))
ART_DIR  = DATA_DIR / "tests"
ART_DIR.mkdir(parents=True, exist_ok=True)

TIMEOUT_LLM   = float(os.environ.get("TIMEOUT_LLM", "120"))
TIMEOUT_IMAGE = float(os.environ.get("TIMEOUT_IMAGE", "600"))
TIMEOUT_TTS   = float(os.environ.get("TIMEOUT_TTS", "120"))

# ----- APP -----
app = FastAPI(title=APP_NAME, version="phase4")


# ===== Utilities =====
def _hash_embedding(text: str, dim: int = EMBEDDING_DIM) -> List[float]:
    """Deterministic embedding (smoke-test friendly, offline, no GPU)."""
    h = 2166136261
    vec = [0.0] * dim
    b = text.encode("utf-8", "ignore")
    for i, ch in enumerate(b):
        h ^= ch
        h = (h * 16777619) & 0xFFFFFFFF
        vec[i % dim] = ((h % 1000003) / 1000003.0)
    norm = sum(v * v for v in vec) ** 0.5
    if norm > 0:
        vec = [v / norm for v in vec]
    return vec


def _qdrant_client() -> Optional[Any]:
    if QdrantClient is None:
        return None
    # Prefer URL (works with docker DNS)
    return QdrantClient(url=QDRANT_URL, timeout=10.0)


def _ensure_collection(q: Any) -> None:
    """Create collection if missing (best-effort)."""
    try:
        existing = q.get_collections()
        names = [c.name for c in getattr(existing, "collections", [])]
        if MEM_COLLECTION in names:
            return
    except Exception:
        # Some versions return dict-like
        try:
            names = [c["name"] for c in q.get_collections()["result"]["collections"]]
            if MEM_COLLECTION in names:
                return
        except Exception:
            pass

    try:
        q.create_collection(
            collection_name=MEM_COLLECTION,
            vectors_config=VectorParams(size=EMBEDDING_DIM, distance=Distance.COSINE),
        )
    except Exception:
        # If it already exists, ignore
        pass


def _qdrant_query_points(q: Any, vector: List[float], limit: int = 5):
    """Compatibility wrapper across qdrant-client versions."""
    if hasattr(q, "query_points"):
        res = q.query_points(
            collection_name=MEM_COLLECTION,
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
            collection_name=MEM_COLLECTION,
            query_vector=vector,
            limit=limit,
            with_payload=True,
        )

    raise AttributeError("Qdrant client has neither query_points nor search")


# ===== Models =====
class HealthOut(BaseModel):
    ok: bool = True
    service: str = APP_NAME
    qdrant_url: str = QDRANT_URL
    collection: str = MEM_COLLECTION


class LLMIn(BaseModel):
    prompt: str
    system: str = "You are a helpful assistant."
    temperature: float = 0.2
    max_tokens: int = 512


class LLMOut(BaseModel):
    ok: bool
    text: str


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


class ImageIn(BaseModel):
    prompt: str
    width: int = 768
    height: int = 768
    steps: int = 20
    cfg: float = 7.0
    ckpt_name: str = "v1-5-pruned-emaonly.safetensors"


class ImageOut(BaseModel):
    ok: bool
    path: str


class TTSIn(BaseModel):
    text: str
    out_name: Optional[str] = None


class TTSOut(BaseModel):
    ok: bool
    path: str


class ChatIn(BaseModel):
    message: str
    use_memory: bool = True
    want_image: bool = False
    want_audio: bool = False
    image_prompt: Optional[str] = None
    voice_text: Optional[str] = None
    top_k: int = 5


class ChatOut(BaseModel):
    ok: bool
    reply: str
    memory_used: bool = False
    memory_hits: int = 0
    image_path: Optional[str] = None
    audio_path: Optional[str] = None


# ===== Health =====
@app.get("/health", response_model=HealthOut)
def health():
    return HealthOut(ok=True)


# ===== LLM =====
async def _call_vllm_chat(prompt: str, system: str, temperature: float, max_tokens: int) -> str:
    url = f"{VLLM_URL}/v1/chat/completions"
    payload = {
        "model": "local-model",
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": prompt},
        ],
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    async with httpx.AsyncClient(timeout=TIMEOUT_LLM) as client:
        r = await client.post(url, json=payload)
        r.raise_for_status()
        j = r.json()
        try:
            return j["choices"][0]["message"]["content"]
        except Exception:
            return json.dumps(j)[:2000]


@app.post("/llm", response_model=LLMOut)
async def llm_call(inp: LLMIn):
    try:
        txt = await _call_vllm_chat(inp.prompt, inp.system, inp.temperature, inp.max_tokens)
        return LLMOut(ok=True, text=txt)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"LLM call failed: {e}")


# ===== MEMORY =====
@app.post("/memory/upsert", response_model=MemoryUpsertOut)
def memory_upsert(inp: MemoryUpsertIn):
    q = _qdrant_client()
    if q is None:
        raise HTTPException(status_code=500, detail="qdrant-client not installed in router image")

    _ensure_collection(q)
    mem_id = inp.id or str(uuid.uuid4())
    vec = _hash_embedding(inp.text)

    payload = {"text": inp.text, "tags": inp.tags, "source": inp.source, "ts": int(time.time())}
    try:
        # Prefer upsert points
        q.upsert(
            collection_name=MEM_COLLECTION,
            points=[PointStruct(id=mem_id, vector=vec, payload=payload)],
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"memory upsert failed: {e}")

    return MemoryUpsertOut(ok=True, id=mem_id)


@app.post("/memory/query", response_model=MemoryQueryOut)
def memory_query(inp: MemoryQueryIn):
    q = _qdrant_client()
    if q is None:
        raise HTTPException(status_code=500, detail="qdrant-client not installed in router image")

    _ensure_collection(q)
    vec = _hash_embedding(inp.query)
    try:
        hits = _qdrant_query_points(q, vec, limit=inp.top_k)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"memory query failed: {e}")

    out: List[MemoryHit] = []
    for h in hits or []:
        # h could be object or dict depending on version
        hid = getattr(h, "id", None) or (h.get("id") if isinstance(h, dict) else None) or "unknown"
        score = getattr(h, "score", None) or (h.get("score") if isinstance(h, dict) else None) or 0.0
        payload = getattr(h, "payload", None) or (h.get("payload") if isinstance(h, dict) else None) or {}
        out.append(
            MemoryHit(
                id=str(hid),
                score=float(score),
                text=str(payload.get("text", "")),
                tags=list(payload.get("tags", []) or []),
                source=str(payload.get("source", "unknown")),
            )
        )

    return MemoryQueryOut(ok=True, results=out)


# ===== IMAGE (ComfyUI) =====
async def _comfy_prompt(workflow: Dict[str, Any]) -> str:
    async with httpx.AsyncClient(timeout=60) as client:
        r = await client.post(f"{COMFY_URL}/prompt", json={"prompt": workflow})
        r.raise_for_status()
        j = r.json()
        return j.get("prompt_id") or j.get("prompt_id".upper()) or j.get("promptId") or ""


async def _comfy_wait_history(prompt_id: str, timeout_s: float = TIMEOUT_IMAGE) -> Dict[str, Any]:
    start = time.time()
    async with httpx.AsyncClient(timeout=30) as client:
        while time.time() - start < timeout_s:
            r = await client.get(f"{COMFY_URL}/history/{prompt_id}")
            if r.status_code == 200:
                j = r.json()
                if j and prompt_id in j:
                    return j[prompt_id]
            await asyncio.sleep(1.0)
    raise RuntimeError("Timed out waiting for ComfyUI history image")


async def _comfy_download_first_png(history: Dict[str, Any], out_path: Path) -> None:
    outputs = history.get("outputs", {}) or {}
    # Find first image entry anywhere
    img = None
    for _, node_out in outputs.items():
        images = node_out.get("images") or []
        if images:
            img = images[0]
            break
    if not img:
        raise RuntimeError("No images in ComfyUI history outputs")

    filename = img.get("filename")
    subfolder = img.get("subfolder", "")
    typ = img.get("type", "output")
    if not filename:
        raise RuntimeError("ComfyUI image missing filename")

    params = {"filename": filename, "subfolder": subfolder, "type": typ}
    async with httpx.AsyncClient(timeout=60) as client:
        r = await client.get(f"{COMFY_URL}/view", params=params)
        r.raise_for_status()
        out_path.write_bytes(r.content)


def _basic_txt2img_workflow(prompt: str, width: int, height: int, steps: int, cfg: float, ckpt_name: str) -> Dict[str, Any]:
    """
    Minimal ComfyUI workflow: LoadCheckpoint -> CLIPTextEncode (pos/neg) -> EmptyLatentImage -> KSampler -> VAEDecode -> SaveImage
    Node IDs are strings.
    """
    return {
        "1": {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": ckpt_name}},
        "2": {"class_type": "CLIPTextEncode", "inputs": {"text": prompt, "clip": ["1", 1]}},
        "3": {"class_type": "CLIPTextEncode", "inputs": {"text": "low quality, blurry, jpeg artifacts", "clip": ["1", 1]}},
        "4": {"class_type": "EmptyLatentImage", "inputs": {"width": width, "height": height, "batch_size": 1}},
        "5": {
            "class_type": "KSampler",
            "inputs": {
                "seed": int(time.time()) % 2_147_483_647,
                "steps": steps,
                "cfg": cfg,
                "sampler_name": "euler",
                "scheduler": "normal",
                "denoise": 1.0,
                "model": ["1", 0],
                "positive": ["2", 0],
                "negative": ["3", 0],
                "latent_image": ["4", 0],
            },
        },
        "6": {"class_type": "VAEDecode", "inputs": {"samples": ["5", 0], "vae": ["1", 2]}},
        "7": {"class_type": "SaveImage", "inputs": {"images": ["6", 0], "filename_prefix": "aios_router"}},
    }


@app.post("/image/txt2img", response_model=ImageOut)
async def txt2img(inp: ImageIn):
    wf = _basic_txt2img_workflow(inp.prompt, inp.width, inp.height, inp.steps, inp.cfg, inp.ckpt_name)
    try:
        prompt_id = await _comfy_prompt(wf)
        if not prompt_id:
            raise RuntimeError("ComfyUI did not return prompt_id")
        hist = await _comfy_wait_history(prompt_id)
        out_path = ART_DIR / f"router_txt2img_{prompt_id}.png"
        await _comfy_download_first_png(hist, out_path)
        if not out_path.exists() or out_path.stat().st_size == 0:
            raise RuntimeError("Generated image file is empty")
        return ImageOut(ok=True, path=str(out_path))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"txt2img failed: {e}")


# ===== TTS (local Piper) =====
_piper_voice = None

def _load_piper():
    global _piper_voice
    if _piper_voice is not None:
        return _piper_voice
    if PiperVoice is None:
        raise RuntimeError("piper-tts not installed in router image")

    model_path = None
    if PIPER_MODEL:
        mp = Path(PIPER_MODEL)
        model_path = mp if mp.is_file() else (PIPER_DIR / PIPER_MODEL)
    else:
        # find first .onnx
        onnx = list(PIPER_DIR.rglob("*.onnx"))
        if onnx:
            model_path = onnx[0]

    if not model_path or not Path(model_path).exists():
        raise RuntimeError(f"Piper voice model not found. Set PIPER_MODEL or ensure *.onnx exists in {PIPER_DIR}")

    _piper_voice = PiperVoice.load(str(model_path))
    return _piper_voice


@app.post("/tts", response_model=TTSOut)
def tts(inp: TTSIn):
    try:
        voice = _load_piper()
        name = inp.out_name or f"tts_{uuid.uuid4().hex}.wav"
        out_path = ART_DIR / name
        # Generate wav bytes using piper voice
        wav_bytes = voice.synthesize(inp.text)
        out_path.write_bytes(wav_bytes)
        if not out_path.exists() or out_path.stat().st_size == 0:
            raise RuntimeError("TTS output file empty")
        return TTSOut(ok=True, path=str(out_path))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"TTS failed: {e}")


# ===== PHASE 4: AGENT /chat =====
@app.post("/chat", response_model=ChatOut)
async def chat(inp: ChatIn):
    mem_snippets: List[str] = []
    mem_hits = 0

    if inp.use_memory:
        try:
            mq = memory_query(MemoryQueryIn(query=inp.message, top_k=inp.top_k))
            mem_hits = len(mq.results)
            for h in mq.results[: inp.top_k]:
                if h.text:
                    mem_snippets.append(f"- {h.text} (tags={h.tags}, source={h.source})")
        except Exception:
            # Memory is optional; don't hard-fail chat
            mem_snippets = []
            mem_hits = 0

    system = (
        "You are an offline, local AI assistant. "
        "Be concise but helpful. If memory context is provided, use it."
    )
    prompt = inp.message
    if mem_snippets:
        prompt = (
            "MEMORY CONTEXT (may be relevant):\n"
            + "\n".join(mem_snippets)
            + "\n\nUSER:\n"
            + inp.message
        )

    reply = await _call_vllm_chat(prompt=prompt, system=system, temperature=0.2, max_tokens=512)

    image_path = None
    audio_path = None

    # Optional tools
    if inp.want_image:
        ip = inp.image_prompt or f"Illustration of: {inp.message}"
        img = await txt2img(ImageIn(prompt=ip))
        image_path = img.path

    if inp.want_audio:
        vt = inp.voice_text or reply
        aud = tts(TTSIn(text=vt))
        audio_path = aud.path

    return ChatOut(
        ok=True,
        reply=reply,
        memory_used=bool(inp.use_memory and mem_snippets),
        memory_hits=mem_hits,
        image_path=image_path,
        audio_path=audio_path,
    )


# Convenience: serve artifacts by filename (optional)
@app.get("/artifacts/{name}")
def get_artifact(name: str):
    p = ART_DIR / name
    if not p.exists():
        raise HTTPException(status_code=404, detail="Artifact not found")
    return FileResponse(str(p))
PY

STEP "3) Host compile-check (catch syntax/indent BEFORE Docker)"
python3 -m py_compile "$ROUTER_DIR/main.py"
PASS "Host router/main.py compiles clean"

STEP "4) Ensure router Dockerfile + requirements exist (create minimal if missing)"
if [[ ! -f "$ROUTER_DIR/Dockerfile" ]]; then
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
  PASS "Created router/Dockerfile"
else
  PASS "router/Dockerfile exists"
fi

if [[ ! -f "$ROUTER_DIR/requirements.txt" ]]; then
  cat > "$ROUTER_DIR/requirements.txt" <<'REQ'
fastapi
uvicorn
httpx
pydantic
python-multipart
qdrant-client
piper-tts
REQ
  PASS "Created router/requirements.txt"
else
  PASS "router/requirements.txt exists"
fi

STEP "5) Build router image (phase4) NO-CACHE"
docker build --no-cache -t ai-os-router:phase4 "$ROUTER_DIR"
PASS "Built ai-os-router:phase4"

STEP "6) Patch docker-compose.yml router image to ai-os-router:phase4 (and remove conflicting build if present)"
COMPOSE="$BASE/docker-compose.yml"
[[ -f "$COMPOSE" ]] || FAIL "Missing docker-compose.yml"

cp -a "$COMPOSE" "$COMPOSE.bak.phase4.$ts"
PASS "Backed up compose -> docker-compose.yml.bak.phase4.$ts"

python3 - <<'PY'
from pathlib import Path
import re

p = Path.home()/"ai-os"/"docker-compose.yml"
s = p.read_text()

# Find router service block (naive indentation-based best effort)
m = re.search(r"(?ms)^\s*router:\s*\n(.*?)(?=^\S|\Z)", s)
if not m:
    raise SystemExit("Could not find router: service in docker-compose.yml")

block = m.group(0)

# Remove build: blocks inside router service (prevents build/image dup problems)
block2 = re.sub(r"(?ms)^\s{4}build:\s*\n(?:^\s{6}.*\n)+", "", block)

# Ensure image: ai-os-router:phase4 exists under router
if re.search(r"(?m)^\s{4}image:\s*", block2):
    block2 = re.sub(r"(?m)^\s{4}image:\s*.*$", "    image: ai-os-router:phase4", block2)
else:
    # Insert image after router: line
    block2 = re.sub(r"(?m)^(router:\s*)$", r"\1\n    image: ai-os-router:phase4", block2)

# Ensure command is not overriding CMD (remove command: if present)
block2 = re.sub(r"(?ms)^\s{4}command:\s*\n(?:^\s{6}.*\n)+", "", block2)
block2 = re.sub(r"(?m)^\s{4}command:\s*.*$", "", block2)

s2 = s[:m.start()] + block2 + s[m.end():]
p.write_text(s2)
print("compose patched")
PY

PASS "Compose router set to image ai-os-router:phase4"

STEP "7) Restart router (keep stack intact)"
docker compose up -d router >/dev/null
PASS "Router restarted"

STEP "8) Wait for /health"
cat > "$BASE/wait-router-ready.sh" <<'WAIT'
#!/usr/bin/env bash
set -Eeuo pipefail
ROUTER="${ROUTER:-http://localhost:8010}"
for i in $(seq 1 40); do
  if curl -fsS "$ROUTER/health" >/dev/null 2>&1; then
    echo "ready"
    exit 0
  fi
  sleep 0.5
done
exit 1
WAIT
chmod +x "$BASE/wait-router-ready.sh"

"$BASE/wait-router-ready.sh" >/dev/null || { docker logs --tail=200 ai-router || true; FAIL "Router did not become healthy"; }
PASS "Router /health OK"

STEP "9) Create Phase 4 contract test (chat + optional tools)"
cat > "$BASE/phase4-test-chat.sh" <<'TEST'
#!/usr/bin/env bash
set -Eeuo pipefail
PASS(){ echo -e "✅  $1"; }
FAIL(){ echo -e "❌  $1"; exit 1; }
STEP(){ echo -e "\n🔹 $1"; }
trap 'FAIL "Aborted (line $LINENO). Last command: $BASH_COMMAND"' ERR

BASE="$HOME/ai-os"
TESTDIR="$BASE/data/shared/tests"
mkdir -p "$TESTDIR"
cd "$BASE"

ROUTER="http://localhost:8010"

STEP "1) Health"
curl -fsS "$ROUTER/health" | python3 - <<'PY'
import json,sys
j=json.load(sys.stdin)
assert j.get("ok") is True
print("ok")
PY
PASS "Router healthy"

STEP "2) Chat (text only, memory on)"
out="$TESTDIR/phase4_chat_text.json"
code="$(curl -sS -o "$out" -w "%{http_code}" -H "Content-Type: application/json" \
  "$ROUTER/chat" \
  -d '{"message":"In one sentence, explain what my homelab AI router does.","use_memory":true,"want_image":false,"want_audio":false}' || true)"

if [[ "$code" != "200" ]]; then
  echo "HTTP $code"
  cat "$out" || true
  FAIL "Chat text request failed"
fi

python3 - <<'PY' "$out"
import json,sys
j=json.load(open(sys.argv[1]))
assert j.get("ok") is True, j
assert isinstance(j.get("reply"), str) and len(j["reply"]) > 0, j
print("reply_len", len(j["reply"]))
print("memory_used", j.get("memory_used"), "memory_hits", j.get("memory_hits"))
PY
PASS "Chat text OK"

STEP "3) Chat with image + audio (optional tools)"
out2="$TESTDIR/phase4_chat_tools.json"
code="$(curl -sS --max-time 900 -o "$out2" -w "%{http_code}" -H "Content-Type: application/json" \
  "$ROUTER/chat" \
  -d '{"message":"Generate a cool cyberpunk server-room visual and narrate it in one sentence.","use_memory":false,"want_image":true,"want_audio":true,"image_prompt":"a neon cyberpunk server room, ultra detailed, sharp focus","voice_text":"Here is your cyberpunk server room scene."}' || true)"

if [[ "$code" != "200" ]]; then
  echo "HTTP $code"
  cat "$out2" || true
  FAIL "Chat tools request failed"
fi

python3 - <<'PY' "$out2"
import json,sys,os
j=json.load(open(sys.argv[1]))
assert j.get("ok") is True, j
img=j.get("image_path")
aud=j.get("audio_path")
assert img and os.path.exists(img) and os.path.getsize(img)>0, ("bad image", img)
assert aud and os.path.exists(aud) and os.path.getsize(aud)>0, ("bad audio", aud)
print("image_ok", img)
print("audio_ok", aud)
PY
PASS "Chat tools OK (image+audio)"

echo -e "\n🎉 PHASE 4 VERIFIED: /chat agent endpoint working (LLM + optional Memory + optional Image + optional Audio)"
echo "Artifacts:"
echo " - $out"
echo " - $out2"
TEST
chmod +x "$BASE/phase4-test-chat.sh"
PASS "Created ./phase4-test-chat.sh"

STEP "10) Run Phase 4 tests"
"$BASE/phase4-test-chat.sh"
PASS "PHASE 4 COMPLETE"
