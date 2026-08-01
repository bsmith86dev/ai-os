#!/usr/bin/env bash
set -euo pipefail
# Create a real solid-red 64x64 PNG, base64 it, send through orchestrator with model=local-llm
python3 - <<'PY' > /tmp/test_image.b64
import base64, io
from PIL import Image
img = Image.new("RGB", (64, 64), (220, 30, 30))
buf = io.BytesIO()
img.save(buf, format="PNG")
print(base64.b64encode(buf.getvalue()).decode())
PY
B64=$(cat /tmp/test_image.b64)
python3 - "$B64" <<'PY' > /tmp/img_req.json
import json, sys
b64 = sys.argv[1]
print(json.dumps({
    "model": "local-llm",
    "messages": [{
        "role": "user",
        "content": [
            {"type": "text", "text": "In one short sentence: what is the dominant color in this image?"},
            {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}}
        ]
    }]
}))
PY
echo "=== POSTing image via orchestrator (model=local-llm; expected: auto-route to local-vision) ==="
curl -sS -X POST http://127.0.0.1:8001/v1/chat/completions \
  -H "Content-Type: application/json" \
  --max-time 240 \
  --data @/tmp/img_req.json | python3 -c 'import sys,json; d=json.load(sys.stdin); print("reply:", repr(d["choices"][0]["message"]["content"][:400]))'
