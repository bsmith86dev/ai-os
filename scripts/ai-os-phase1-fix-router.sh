#!/usr/bin/env bash
set -Eeuo pipefail

PASS() { echo -e "✅  $1"; }
FAIL() { echo -e "❌  $1"; exit 1; }
STEP() { echo -e "\n🔹 $1"; }

trap 'FAIL "Script aborted unexpectedly (line $LINENO)"' ERR

BASE="$HOME/ai-os"
COMPOSE="$BASE/docker-compose.yml"
ROUTER_DIR="$BASE/router"
MAIN="$ROUTER_DIR/main.py"

# Piper voice
PIPER_DIR="$BASE/data/shared/piper"
PIPER_ONNX="$PIPER_DIR/en_US-lessac-medium.onnx"
PIPER_JSON="$PIPER_DIR/en_US-lessac-medium.onnx.json"

STEP "Step 1: Sanity checks"
command -v docker >/dev/null || FAIL "docker not found"
command -v jq >/dev/null || FAIL "jq missing (sudo apt install -y jq)"
command -v hf >/dev/null || FAIL "hf CLI missing"
test -f "$COMPOSE" || FAIL "docker-compose.yml missing"
mkdir -p "$ROUTER_DIR" "$PIPER_DIR" "$BASE/data/shared/tests"
PASS "Prereqs OK"

STEP "Step 2: Backup existing router/main.py (if present)"
if [[ -f "$MAIN" ]]; then
  cp "$MAIN" "$MAIN.bak.$(date +%s)"
  PASS "Backed up main.py"
else
  PASS "No existing main.py (creating new)"
fi

STEP "Step 3: Write router/main.py (LLM + ComfyUI + local Piper TTS)"
cat > "$MAIN" <<'PY'
from fastapi import FastAPI
from pydantic import BaseModel
import os, httpx, time, uuid, base64, subprocess, pathlib, random, asyncio

OLLAMA_URL = os.getenv("OLLAMA_URL", "http://ollama:11434")
VLLM_URL   = os.getenv("VLLM_URL",   "http://vllm:8000")
# IMPORTANT: inside docker network, comfyui is reachable on port 3001 (container internal),
# your compose publishes host 8188 -> container 3001.
COMFY_URL  = os.getenv("COMFY_URL",  "http://comfyui:3001")
STT_URL    = os.getenv("STT_URL",    "http://stt-whisper:9000")
SHARED_DIR = os.getenv("SHARED_DIR", "/data/shared")

PIPER_MODEL = os.getenv("PIPER_MODEL", f"{SHARED_DIR}/piper/en_US-lessac-medium.onnx")
PIPER_JSON  = os.getenv("PIPER_JSON",  f"{SHARED_DIR}/piper/en_US-lessac-medium.onnx.json")

app = FastAPI(title="AI-OS Router")

class ChatReq(BaseModel):
    provider: str = "vllm"
    model: str = "qwen2.5-coder"
    prompt: str
    temperature: float = 0.2

class Txt2ImgReq(BaseModel):
    prompt: str
    negative: str = "blurry, low quality, watermark, text"
    width: int = 768
    height: int = 768
    steps: int = 20
    cfg: float = 7.0
    sampler: str = "euler"
    scheduler: str = "karras"
    ckpt_name: str = "v1-5-pruned-emaonly.safetensors"
    seed: int | None = None

class TTSReq(BaseModel):
    text: str

@app.get("/health")
def health():
    return {"ok": True}

@app.post("/text/chat")
async def chat(req: ChatReq):
    if req.provider.lower() == "ollama":
        url = f"{OLLAMA_URL}/api/chat"
        payload = {"model": req.model, "messages":[{"role":"user","content":req.prompt}], "stream": False}
        async with httpx.AsyncClient(timeout=180) as client:
            r = await client.post(url, json=payload)
            r.raise_for_status()
            data = r.json()
            return {"text": data.get("message", {}).get("content", "")}
    else:
        url = f"{VLLM_URL}/v1/chat/completions"
        payload = {"model": req.model, "messages":[{"role":"user","content":req.prompt}], "temperature": req.temperature}
        async with httpx.AsyncClient(timeout=180) as client:
            r = await client.post(url, json=payload)
            r.raise_for_status()
            data = r.json()
            return {"text": data["choices"][0]["message"]["content"]}

def _workflow_txt2img(prompt: str, negative: str, width: int, height: int,
                      steps: int, cfg: float, sampler: str, scheduler: str,
                      ckpt_name: str, seed: int) -> dict:
    return {
      "1": {"class_type":"CheckpointLoaderSimple","inputs":{"ckpt_name": ckpt_name}},
      "2": {"class_type":"CLIPTextEncode","inputs":{"text": prompt, "clip":["1",1]}},
      "3": {"class_type":"CLIPTextEncode","inputs":{"text": negative, "clip":["1",1]}},
      "4": {"class_type":"EmptyLatentImage","inputs":{"width": width, "height": height, "batch_size": 1}},
      "5": {"class_type":"KSampler","inputs":{
            "model":["1",0],
            "seed": seed,
            "steps": steps,
            "cfg": cfg,
            "sampler_name": sampler,
            "scheduler": scheduler,
            "positive":["2",0],
            "negative":["3",0],
            "latent_image":["4",0],
            "denoise": 1.0
      }},
      "6": {"class_type":"VAEDecode","inputs":{"samples":["5",0],"vae":["1",2]}},
      "7": {"class_type":"SaveImage","inputs":{"images":["6",0],"filename_prefix":"router_txt2img"}}
    }

async def _wait_for_image(client: httpx.AsyncClient, prompt_id: str, timeout_s: int = 180):
    t0 = time.time()
    while time.time() - t0 < timeout_s:
        hr = await client.get(f"{COMFY_URL}/history/{prompt_id}")
        if hr.status_code == 200:
            h = hr.json()
            item = h.get(prompt_id) or next(iter(h.values()), None)
            if item and "outputs" in item:
                for _node_id, out in item["outputs"].items():
                    imgs = out.get("images") or []
                    if imgs:
                        return imgs[0]
        await asyncio.sleep(0.5)
    raise RuntimeError("Timed out waiting for ComfyUI history image")

@app.post("/image/txt2img")
async def txt2img(req: Txt2ImgReq):
    seed = req.seed if req.seed is not None else random.randint(1, 2**31-1)
    wf = _workflow_txt2img(req.prompt, req.negative, req.width, req.height, req.steps, req.cfg,
                          req.sampler, req.scheduler, req.ckpt_name, seed)
    async with httpx.AsyncClient(timeout=300) as client:
        r = await client.post(f"{COMFY_URL}/prompt", json={"prompt": wf})
        r.raise_for_status()
        prompt_id = r.json().get("prompt_id")
        if not prompt_id:
            return {"error": "No prompt_id from ComfyUI", "raw": r.text}

        img = await _wait_for_image(client, prompt_id)
        filename = img.get("filename")
        subfolder = img.get("subfolder", "")
        img_type = img.get("type", "output")

        if not filename:
            return {"error": "No filename in ComfyUI output", "image_meta": img}

        params = {"filename": filename, "type": img_type, "subfolder": subfolder}
        img_r = await client.get(f"{COMFY_URL}/view", params=params)
        img_r.raise_for_status()
        b64 = base64.b64encode(img_r.content).decode("utf-8")
        return {"image": b64, "prompt_id": prompt_id, "filename": filename}

@app.post("/audio/tts")
async def tts(req: TTSReq):
    model = pathlib.Path(PIPER_MODEL)
    js = pathlib.Path(PIPER_JSON)

    if not model.exists() or not js.exists():
        return {"error": "Piper model missing", "expected": [str(model), str(js)]}

    out_dir = pathlib.Path(SHARED_DIR) / "tests"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_wav = out_dir / f"tts_{uuid.uuid4().hex}.wav"

    cmd = ["piper", "--model", str(model), "--config", str(js), "--output_file", str(out_wav)]
    p = subprocess.run(cmd, input=req.text.encode("utf-8"), stdout=subprocess.PIPE, stderr=subprocess.PIPE)

    if p.returncode != 0:
        return {"error": "piper failed", "stderr": p.stderr.decode("utf-8")[:2000]}

    b64 = base64.b64encode(out_wav.read_bytes()).decode("utf-8")
    return {"audio": b64, "file": str(out_wav)}
PY
PASS "router/main.py written"

STEP "Step 4: Ensure Piper voice model exists (HF download, compatible flags only)"
if [[ -f "$PIPER_ONNX" && -f "$PIPER_JSON" ]]; then
  PASS "Piper voice already present"
else
  export HF_HUB_ENABLE_HF_TRANSFER=1

  # Download into the piper dir (no symlink flags; compatible with older hf)
  hf download rhasspy/piper-voices \
    "en/en_US/lessac/medium/en_US-lessac-medium.onnx" \
    "en/en_US/lessac/medium/en_US-lessac-medium.onnx.json" \
    --local-dir "$PIPER_DIR"

  # Flatten to expected names
  if [[ -f "$PIPER_DIR/en/en_US/lessac/medium/en_US-lessac-medium.onnx" ]]; then
    mv "$PIPER_DIR/en/en_US/lessac/medium/en_US-lessac-medium.onnx" "$PIPER_ONNX"
    mv "$PIPER_DIR/en/en_US/lessac/medium/en_US-lessac-medium.onnx.json" "$PIPER_JSON"
    rm -rf "$PIPER_DIR/en"
  fi

  [[ -f "$PIPER_ONNX" && -f "$PIPER_JSON" ]] || FAIL "Piper files still missing after download"
  PASS "Piper voice downloaded"
fi

STEP "Step 5: Patch router deps in docker-compose.yml (ensure piper-tts installed)"
python3 - <<'PY'
import re, pathlib
p = pathlib.Path.home() / "ai-os" / "docker-compose.yml"
txt = p.read_text()

m = re.search(r'pip install --no-cache-dir ([^&"]+)\s*&&', txt)
if not m:
    raise SystemExit("Could not find router pip install command to patch")

pkgs = m.group(1).strip().split()
need = ["fastapi","uvicorn","httpx","pydantic","python-multipart","piper-tts"]

for n in need:
    if n not in pkgs:
        pkgs.append(n)

new = "pip install --no-cache-dir " + " ".join(pkgs) + " &&"
txt2 = re.sub(r'pip install --no-cache-dir ([^&"]+)\s*&&', new, txt, count=1)
p.write_text(txt2)
print("patched pkgs:", " ".join(pkgs))
PY
PASS "Compose router deps patched"

STEP "Step 6: Validate compose + recreate router"
docker compose config >/dev/null || FAIL "Compose invalid after patch"
docker compose up -d --force-recreate --no-deps router
sleep 5
PASS "Router recreated"

STEP "Step 7: Quick functional checks"
curl -sf http://localhost:8010/health >/dev/null && PASS "Router /health OK" || FAIL "Router /health failed"

IMG_JSON=$(curl -sf http://localhost:8010/image/txt2img \
  -H "Content-Type: application/json" \
  -d '{"prompt":"test image of a simple geometric logo","width":512,"height":512,"steps":8,"cfg":6.5}')
echo "$IMG_JSON" | jq -e '.image' >/dev/null && PASS "Image endpoint returns base64" || FAIL "Image endpoint missing .image (inspect router logs)"

TTS_JSON=$(curl -sf http://localhost:8010/audio/tts \
  -H "Content-Type: application/json" \
  -d '{"text":"Hello. This is a TTS test."}')
echo "$TTS_JSON" | jq -e '.audio' >/dev/null && PASS "TTS endpoint returns base64" || FAIL "TTS endpoint missing .audio (inspect router logs)"

echo -e "\n🎉 PHASE 1 ROUTER FIX APPLIED"
