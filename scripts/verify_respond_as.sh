#!/usr/bin/env bash
set -euo pipefail
# Wait briefly for orchestrator to be ready
for i in 1 2 3 4 5 6 7 8 9 10; do
  if curl -sS -o /dev/null --max-time 2 http://127.0.0.1:8001/healthz; then break; fi
  sleep 2
done

# Reuse the streaming image request from earlier
python3 - <<'PY' > /tmp/test_image.b64
import base64, io
from PIL import Image
img = Image.new("RGB", (96, 96), (40, 200, 80))
buf = io.BytesIO()
img.save(buf, format="PNG")
print(base64.b64encode(buf.getvalue()).decode())
PY
B64=$(cat /tmp/test_image.b64)
python3 - "$B64" <<'PY' > /tmp/stream_req.json
import json, sys
b64 = sys.argv[1]
print(json.dumps({
  "model": "local-llm",
  "stream": True,
  "messages": [{
    "role": "user",
    "content": [
      {"type": "text", "text": "What color dominates this image? Reply in five words or fewer."},
      {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}}
    ]
  }]
}))
PY

echo "=== Streaming POST (request model=local-llm, attached image expected to auto-route to vision) ==="
RAW=/tmp/stream_after.bin
curl -sS -N -X POST http://127.0.0.1:8001/v1/chat/completions \
  -H "Content-Type: application/json" -H "Accept: text/event-stream" \
  --max-time 180 --data @/tmp/stream_req.json --output "$RAW"

echo "--- bytes: $(wc -c < "$RAW") ---"
python3 - "$RAW" <<'PY'
import sys, json
raw = open(sys.argv[1], "rb").read()
events = [e for e in raw.split(b"\n\n") if e.strip()]
models_seen = set()
first_delta = None
content_pieces = []
for e in events:
    line = e.strip()
    if not line.startswith(b"data: "): continue
    payload = line[6:]
    if payload == b"[DONE]": continue
    try:
        obj = json.loads(payload)
    except Exception:
        continue
    if "model" in obj:
        models_seen.add(obj["model"])
    try:
        delta = obj["choices"][0]["delta"]
    except Exception:
        continue
    if first_delta is None:
        first_delta = delta
    if "content" in delta:
        content_pieces.append(delta["content"])
print(f"events: {len(events)}")
print(f"models field in chunks: {models_seen}")
print(f"first delta: {first_delta}")
print(f"assembled reply: {''.join(content_pieces)[:300]!r}")
PY

echo "=== Non-streaming POST (same body, stream=false) ==="
python3 - "$B64" <<'PY' > /tmp/nostream_req.json
import json, sys
b64 = sys.argv[1]
print(json.dumps({
  "model": "local-llm",
  "stream": False,
  "messages": [{
    "role": "user",
    "content": [
      {"type": "text", "text": "Reply with exactly one word naming the dominant color."},
      {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}}
    ]
  }]
}))
PY
curl -sS -X POST http://127.0.0.1:8001/v1/chat/completions \
  -H "Content-Type: application/json" --max-time 180 --data @/tmp/nostream_req.json \
  | python3 -c 'import sys,json; d=json.load(sys.stdin); print("model field:", d.get("model")); print("reply:", repr(d["choices"][0]["message"]["content"][:200]))'
