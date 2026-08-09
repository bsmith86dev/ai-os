#!/usr/bin/env bash
set -Eeuo pipefail

PASS() { echo "✅  $1"; }
FAIL() { echo "❌  $1"; exit 1; }

OUT_DIR="$HOME/ai-os/data/shared/tests"
mkdir -p "$OUT_DIR"

echo "=== IMAGE CONTRACT TEST ==="

RESP=$(curl -sf http://localhost:8010/image/txt2img \
  -H "Content-Type: application/json" \
  -d '{
    "prompt":"a futuristic cybersecurity command center, cinematic lighting",
    "width":768,
    "height":768,
    "steps":20,
    "cfg":7.0
  }') || FAIL "Router or ComfyUI not reachable"

IMG=$(echo "$RESP" | jq -r '.image // empty')

[[ -n "$IMG" ]] || FAIL "No image returned by router"

FILE="$OUT_DIR/image_test.png"
echo "$IMG" | base64 -d > "$FILE" || FAIL "Failed to decode image"

[[ -s "$FILE" ]] || FAIL "Generated image is empty"

PASS "Image generated successfully"
echo "Saved: $FILE"
