#!/usr/bin/env bash
set -euo pipefail
# Reproduce the streaming-vision path that LibreChat hit. Dump raw SSE
# bytes and try to JSON-parse each frame to spot torn ones.
python3 - <<'PY' > /tmp/test_image.b64
import base64, io
from PIL import Image
img = Image.new("RGB", (96, 96), (30, 120, 220))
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
      {"type": "text", "text": "Describe this image in one sentence."},
      {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}}
    ]
  }]
}))
PY

echo "=== Streaming POST to orchestrator (model=local-llm, stream=true, image attached) ==="
RAW=/tmp/stream_raw.bin
curl -sS -N -X POST http://127.0.0.1:8001/v1/chat/completions \
  -H "Content-Type: application/json" \
  -H "Accept: text/event-stream" \
  --max-time 180 \
  --data @/tmp/stream_req.json \
  --output "$RAW"

echo "--- byte count: $(wc -c < "$RAW") ---"
echo "--- first 800 bytes (rendered) ---"
head -c 800 "$RAW"; echo
echo "--- frame parse check ---"
python3 - "$RAW" <<'PY'
import sys, json, re
raw = open(sys.argv[1], "rb").read()
# Split on the SSE event terminator \n\n; lone \n in payload would tear.
events = raw.split(b"\n\n")
total = sum(1 for e in events if e.strip())
ok = bad = 0
bad_samples = []
for e in events:
    e = e.strip()
    if not e: continue
    # A well-formed event is one or more lines starting with "data:" or ":"
    payload = b""
    for line in e.split(b"\n"):
        if line.startswith(b"data: "):
            payload = line[6:]
            break
        elif line.startswith(b"data:"):
            payload = line[5:]
            break
    if payload == b"[DONE]":
        ok += 1
        continue
    try:
        obj = json.loads(payload)
        ok += 1
    except Exception as ex:
        bad += 1
        if len(bad_samples) < 3:
            bad_samples.append((str(ex), e[:240]))
print(f"events: {total}  ok: {ok}  malformed: {bad}")
for ex, sample in bad_samples:
    print(f"  bad frame ({ex}): {sample!r}")
PY
