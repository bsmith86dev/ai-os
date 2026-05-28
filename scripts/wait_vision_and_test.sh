#!/usr/bin/env bash
set -euo pipefail
echo "=== Waiting for ai-vision /v1/models to return 200 ==="
for i in 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20 21 22 23 24 25 26 27 28 29 30; do
  CODE=$(curl -sS -o /dev/null -w "%{http_code}" --max-time 3 http://127.0.0.1:8002/v1/models || echo 000)
  if [ "$CODE" = "200" ]; then
    echo "ai-vision ready after poll #$i"
    curl -sS --max-time 5 http://127.0.0.1:8002/v1/models | python3 -c 'import sys,json; d=json.load(sys.stdin); print("models:", [m["id"] for m in d.get("data",[])])'
    echo "=== End-to-end image test via orchestrator (model=local-llm) ==="
    curl -sS -X POST http://127.0.0.1:8001/v1/chat/completions \
      -H "Content-Type: application/json" \
      --max-time 240 \
      --data @/tmp/img_req.json | python3 -c 'import sys,json; d=json.load(sys.stdin); print("reply:", repr(d["choices"][0]["message"]["content"][:300]))'
    exit 0
  fi
  echo "poll #$i: code=$CODE; sleeping 5s"
  sleep 5
done
echo "ai-vision still not ready after 150s; tail of logs:"
docker logs ai-vision 2>&1 | tail -15
exit 1
