#!/usr/bin/env bash
set -Eeuo pipefail

PASS(){ echo -e "✅  $1"; }
WARN(){ echo -e "⚠️  $1"; }
FAIL(){ echo -e "❌  $1"; exit 1; }
STEP(){ echo -e "\n🔹 $1"; }

trap 'FAIL "Script aborted (line $LINENO). Last command: $BASH_COMMAND"' ERR

BASE="$HOME/ai-os"
cd "$BASE"

TESTDIR="$BASE/data/shared/tests"
mkdir -p "$TESTDIR"

need_cmd(){ command -v "$1" >/dev/null 2>&1 || FAIL "Missing command: $1"; }

STEP "0) Prereqs"
need_cmd docker
need_cmd curl
need_cmd awk
need_cmd sed
need_cmd grep
need_cmd jq
PASS "Runtime prerequisites OK"

STEP "1) Quick status"
docker compose ps | sed -n '1,120p' || true

STEP "2) Basic reachability (host -> ComfyUI and router)"
curl -fsS "http://localhost:8188/system_stats" >/dev/null && PASS "ComfyUI /system_stats reachable (host)" || FAIL "ComfyUI not reachable on http://localhost:8188"
curl -fsS "http://localhost:8010/health" >/dev/null && PASS "Router /health reachable (host)" || WARN "Router /health not reachable (we'll keep going)"

STEP "3) Confirm checkpoint exists in ComfyUI"
# This image stores ComfyUI under /workspace/ComfyUI inside the mounted /workspace volume.
docker exec ai-comfyui bash -lc 'ls -1 /workspace/ComfyUI/models/checkpoints 2>/dev/null || true' | head -n 50 || true
if docker exec ai-comfyui bash -lc 'test -f /workspace/ComfyUI/models/checkpoints/v1-5-pruned-emaonly.safetensors'; then
  PASS "Checkpoint present: v1-5-pruned-emaonly.safetensors"
else
  WARN "Checkpoint missing in container; attempting to copy from host shared dir if present"
  if [[ -f "$BASE/data/shared/models/checkpoints/v1-5-pruned-emaonly.safetensors" ]]; then
    docker cp "$BASE/data/shared/models/checkpoints/v1-5-pruned-emaonly.safetensors" \
      ai-comfyui:/workspace/ComfyUI/models/checkpoints/ || FAIL "docker cp checkpoint failed"
    PASS "Checkpoint copied into ComfyUI"
  else
    FAIL "Checkpoint missing. Expected either in container checkpoints dir or host: $BASE/data/shared/models/checkpoints/"
  fi
fi

STEP "4) Detect PyTorch/5090 (sm_120) incompatibility"
# Look for the smoking gun warning in comfyui.log
if docker exec ai-comfyui bash -lc 'grep -q "sm_120 is not compatible" /workspace/logs/comfyui.log 2>/dev/null'; then
  WARN "Detected sm_120 incompatibility in ComfyUI log (PyTorch too old for RTX 5090)"
  NEED_TORCH_UPGRADE="yes"
else
  NEED_TORCH_UPGRADE="no"
  PASS "No sm_120 incompatibility string found in comfyui.log"
fi

# Also check what torch thinks inside the venv (more reliable)
STEP "5) Inspect torch inside ComfyUI venv"
docker exec ai-comfyui bash -lc '
set -e
VENV="/workspace/ComfyUI/venv"
if [[ -x "$VENV/bin/python" ]]; then
  "$VENV/bin/python" - <<PY
import torch, sys
print("torch:", torch.__version__)
print("cuda available:", torch.cuda.is_available())
print("cuda version:", getattr(torch.version, "cuda", None))
print("arch list:", torch.cuda.get_arch_list() if torch.cuda.is_available() else [])
PY
else
  echo "No venv python at $VENV/bin/python"
  exit 2
fi
' | sed -n '1,50p' || WARN "Could not query torch (ComfyUI venv may be unusual in this image)"

STEP "6) Upgrade PyTorch in ComfyUI venv (only if needed)"
if [[ "${NEED_TORCH_UPGRADE}" == "yes" ]]; then
  # PyTorch install selector now provides CUDA 12.8 wheels via this index-url. :contentReference[oaicite:1]{index=1}
  PASS "Upgrading torch/vision/audio to CUDA 12.8 wheels (cu128) inside ComfyUI venv"
  docker exec ai-comfyui bash -lc '
set -e
VENV="/workspace/ComfyUI/venv"
source "$VENV/bin/activate"
python -m pip install -U pip
# Replace torch stack with cu128 wheels
pip install -U torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu128
python - <<PY
import torch
print("NEW torch:", torch.__version__)
print("cuda:", getattr(torch.version,"cuda",None))
print("arch list:", torch.cuda.get_arch_list() if torch.cuda.is_available() else [])
PY
' || FAIL "Torch upgrade inside ComfyUI failed"
  PASS "Torch upgraded inside ComfyUI venv"
else
  PASS "Torch upgrade not required (skipping)"
fi

STEP "7) Restart ComfyUI cleanly"
docker restart ai-comfyui >/dev/null
PASS "ai-comfyui restarted"

STEP "8) Wait for ComfyUI API to be ready"
for i in {1..60}; do
  if curl -fsS "http://localhost:8188/system_stats" >/dev/null; then
    PASS "ComfyUI ready"
    break
  fi
  sleep 2
  [[ $i -eq 60 ]] && FAIL "ComfyUI did not become ready in time"
done

STEP "9) Direct ComfyUI API txt2img (no router yet)"
# Minimal workflow that should exist in base ComfyUI.
# It writes outputs to ComfyUI's output folder; we then fetch via /view.
WF="$TESTDIR/comfy_workflow.json"
cat > "$WF" <<'JSON'
{
  "prompt": {
    "1": { "class_type": "CheckpointLoaderSimple", "inputs": { "ckpt_name": "v1-5-pruned-emaonly.safetensors" } },
    "2": { "class_type": "CLIPTextEncode", "inputs": { "text": "a futuristic cybersecurity command center, cinematic lighting, ultra detailed, sharp focus", "clip": ["1", 1] } },
    "3": { "class_type": "CLIPTextEncode", "inputs": { "text": "blurry, low quality, watermark, text", "clip": ["1", 1] } },
    "4": { "class_type": "EmptyLatentImage", "inputs": { "width": 768, "height": 768, "batch_size": 1 } },
    "5": { "class_type": "KSampler", "inputs": { "model": ["1", 0], "seed": 42, "steps": 20, "cfg": 7.0, "sampler_name": "euler", "scheduler": "karras", "positive": ["2", 0], "negative": ["3", 0], "latent_image": ["4", 0], "denoise": 1.0 } },
    "6": { "class_type": "VAEDecode", "inputs": { "samples": ["5", 0], "vae": ["1", 2] } },
    "7": { "class_type": "SaveImage", "inputs": { "images": ["6", 0], "filename_prefix": "phase1_api_test" } }
  }
}
JSON

# Submit
RESP="$(curl -fsS "http://localhost:8188/prompt" \
  -H "Content-Type: application/json" \
  -d @"$WF")" || FAIL "ComfyUI /prompt submit failed"
PROMPT_ID="$(echo "$RESP" | jq -r '.prompt_id // empty')"
[[ -n "$PROMPT_ID" ]] || FAIL "No prompt_id returned from ComfyUI. Response: $RESP"
PASS "ComfyUI accepted workflow. prompt_id=$PROMPT_ID"

# Poll history for image
OUT_JSON="$TESTDIR/comfy_history_${PROMPT_ID}.json"
IMG_URL=""
for i in {1..180}; do
  H="$(curl -fsS "http://localhost:8188/history/${PROMPT_ID}" || true)"
  if echo "$H" | jq -e '.["'"$PROMPT_ID"'"].outputs' >/dev/null 2>&1; then
    echo "$H" > "$OUT_JSON"
    # Find the first saved image record
    FILENAME="$(jq -r '.["'"$PROMPT_ID"'"].outputs[]?.images[]?.filename // empty' "$OUT_JSON" | head -n1)"
    SUBFOLDER="$(jq -r '.["'"$PROMPT_ID"'"].outputs[]?.images[]?.subfolder // empty' "$OUT_JSON" | head -n1)"
    TYPE="$(jq -r '.["'"$PROMPT_ID"'"].outputs[]?.images[]?.type // "output"' "$OUT_JSON" | head -n1)"
    if [[ -n "$FILENAME" ]]; then
      # Build /view URL
      # /view?filename=...&subfolder=...&type=output
      IMG_URL="http://localhost:8188/view?filename=$(python3 -c "import urllib.parse; print(urllib.parse.quote('''$FILENAME'''))")&subfolder=$(python3 -c "import urllib.parse; print(urllib.parse.quote('''$SUBFOLDER'''))")&type=$TYPE"
      break
    fi
  fi
  sleep 2
done

[[ -n "$IMG_URL" ]] || {
  docker exec ai-comfyui bash -lc 'tail -n 120 /workspace/logs/comfyui.log' | sed -n '1,120p' || true
  FAIL "ComfyUI never produced an image in history (this usually means torch/GPU mismatch or model load failure)"
}

OUT_PNG="$TESTDIR/comfy_api_test.png"
curl -fsS "$IMG_URL" -o "$OUT_PNG" || FAIL "Failed to download ComfyUI image via /view"
[[ -s "$OUT_PNG" ]] && PASS "ComfyUI API image generated: $OUT_PNG" || FAIL "Downloaded image is empty"

STEP "10) Router txt2img test (save whatever comes back)"
ROUTER_OUT="$TESTDIR/router_txt2img_response.bin"
HTTP_CODE="$(curl -sS -o "$ROUTER_OUT" -w "%{http_code}" \
  --max-time 600 \
  "http://localhost:8010/image/txt2img" \
  -H "Content-Type: application/json" \
  -d '{"prompt":"a cyberpunk server room glowing neon, ultra detailed, sharp focus","width":768,"height":768,"steps":20,"cfg":7.0,"ckpt_name":"v1-5-pruned-emaonly.safetensors"}')"

if [[ "$HTTP_CODE" != "200" ]]; then
  echo "---- router response (first 400 bytes) ----"
  head -c 400 "$ROUTER_OUT" || true
  echo
  FAIL "Router /image/txt2img returned HTTP $HTTP_CODE"
fi

# Try to detect output type
FILETYPE="$(file -b --mime-type "$ROUTER_OUT" 2>/dev/null || echo "")"
if [[ "$FILETYPE" == "image/png" ]]; then
  mv -f "$ROUTER_OUT" "$TESTDIR/router_txt2img.png"
  PASS "Router returned PNG مباشرة: $TESTDIR/router_txt2img.png"
else
  # Assume JSON
  if jq -e . >/dev/null 2>&1 < "$ROUTER_OUT"; then
    # Look for base64 field named image or png_b64, or a path
    B64="$(jq -r '.image // .png_b64 // empty' < "$ROUTER_OUT")"
    PATHF="$(jq -r '.path // .file // empty' < "$ROUTER_OUT")"
    if [[ -n "$B64" ]]; then
      echo "$B64" | base64 -d > "$TESTDIR/router_txt2img.png" || FAIL "Failed decoding base64 image"
      PASS "Router returned JSON base64 image: $TESTDIR/router_txt2img.png"
    elif [[ -n "$PATHF" && -f "$PATHF" ]]; then
      cp -f "$PATHF" "$TESTDIR/router_txt2img.png"
      PASS "Router returned file path; copied to: $TESTDIR/router_txt2img.png"
    else
      echo "---- router JSON ----"
      cat "$ROUTER_OUT"
      echo
      FAIL "Router returned JSON but no recognizable image field/path"
    fi
  else
    FAIL "Router returned non-PNG, non-JSON content (mime=$FILETYPE). Saved: $ROUTER_OUT"
  fi
fi

STEP "11) Done"
PASS "PHASE 1 (IMAGES) VERIFIED end-to-end"
echo "Artifacts saved in: $TESTDIR"
