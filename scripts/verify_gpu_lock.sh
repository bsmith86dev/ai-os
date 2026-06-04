#!/usr/bin/env bash
set -euo pipefail
echo "=== Waiting for orchestrator healthz ==="
for i in 1 2 3 4 5 6 7 8 9 10; do
  if curl -sS -o /dev/null --max-time 2 http://127.0.0.1:8001/healthz; then echo "ok"; break; fi
  sleep 2
done

# Prepare a real image and two request bodies
python3 - <<'PY'
import base64, io, json
from PIL import Image
img = Image.new("RGB", (160, 160), (255, 165, 0))
buf = io.BytesIO(); img.save(buf, format="PNG")
b64 = base64.b64encode(buf.getvalue()).decode()

img_req = {
  "model": "local-llm", "stream": True,
  "messages": [{"role": "user", "content": [
      {"type": "text", "text": "Reply with exactly one word naming the dominant color in this image."},
      {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}}
  ]}]
}
txt_req = {
  "model": "local-llm", "stream": True,
  "messages": [{"role": "user", "content": "Reply with exactly: PONG"}]
}
open("/tmp/img_req.json","w").write(json.dumps(img_req))
open("/tmp/txt_req.json","w").write(json.dumps(txt_req))
PY

post() {
  local body=$1; local out=$2
  curl -sS -N -X POST http://127.0.0.1:8001/v1/chat/completions \
    -H "Content-Type: application/json" -H "Accept: text/event-stream" \
    --max-time 600 --data @"$body" --output "$out"
}

echo "=== Firing image + text requests concurrently ==="
post /tmp/img_req.json /tmp/img_out.bin &
PID_IMG=$!
sleep 1  # so they overlap but image goes first
post /tmp/txt_req.json /tmp/txt_out.bin &
PID_TXT=$!

wait $PID_IMG && echo "image request returned" || echo "image request failed"
wait $PID_TXT && echo "text request returned" || echo "text request failed"

echo "=== Parse both streams ==="
python3 - <<'PY'
import json, pathlib
for name, path in [("image", "/tmp/img_out.bin"), ("text", "/tmp/txt_out.bin")]:
    raw = pathlib.Path(path).read_bytes()
    events = [e.strip() for e in raw.split(b"\n\n") if e.strip()]
    content = []
    models = set()
    bad = 0
    for e in events:
        if not e.startswith(b"data: "): continue
        payload = e[6:]
        if payload == b"[DONE]": continue
        try:
            obj = json.loads(payload)
        except Exception:
            bad += 1; continue
        if isinstance(obj, dict) and "model" in obj:
            models.add(obj["model"])
        try:
            d = obj["choices"][0]["delta"]
            if "content" in d: content.append(d["content"])
        except Exception:
            bad += 1
    print(f"[{name}] events={len(events)} bad={bad} model_in_chunks={models}")
    print(f"[{name}] reply={''.join(content)[:160]!r}")
PY

echo "=== Orchestrator log tail (look for clean lock+ready transitions, no flapping) ==="
docker logs --tail 30 ai-orchestrator 2>&1 | grep -E '\[GPU\]|POST /v1/chat' | tail -25
