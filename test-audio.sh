#!/usr/bin/env bash
set -Eeuo pipefail

PASS() { echo "✅  $1"; }
FAIL() { echo "❌  $1"; exit 1; }

OUT="$HOME/ai-os/data/shared/tests"
mkdir -p "$OUT"

echo "=== AUDIO CONTRACT TEST ==="

TEXT_RESP=$(curl -sf http://localhost:8010/text/chat \
  -H "Content-Type: application/json" \
  -d '{"prompt":"Say the word hello.","temperature":0.0}') \
  || FAIL "LLM failed"

TEXT=$(echo "$TEXT_RESP" | jq -r '.text')
[[ -n "$TEXT" ]] || FAIL "No text for TTS"

AUDIO_RESP=$(curl -sf http://localhost:8010/audio/tts \
  -H "Content-Type: application/json" \
  -d "{\"text\":\"$TEXT\"}") || FAIL "TTS failed"

AUDIO=$(echo "$AUDIO_RESP" | jq -r '.audio // empty')
[[ -n "$AUDIO" ]] || FAIL "No audio returned"

FILE="$OUT/audio_test.wav"
echo "$AUDIO" | base64 -d > "$FILE" || FAIL "Audio decode failed"

[[ -s "$FILE" ]] || FAIL "Audio file empty"

PASS "Audio generated successfully"
echo "Saved: $FILE"
