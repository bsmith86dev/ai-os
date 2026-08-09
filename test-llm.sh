#!/usr/bin/env bash
set -Eeuo pipefail

PASS() { echo "✅  $1"; }
FAIL() { echo "❌  $1"; exit 1; }

echo "=== LLM CONTRACT TEST ==="

RESP=$(curl -sf http://localhost:8010/text/chat \
  -H "Content-Type: application/json" \
  -d '{
    "provider":"vllm",
    "model":"qwen2.5-coder",
    "prompt":"Return the word OK only.",
    "temperature":0.0
  }') || FAIL "Router or vLLM not reachable"

echo "$RESP" | jq -e '.text' >/dev/null || FAIL "Missing .text field"

TEXT=$(echo "$RESP" | jq -r '.text')

[[ -n "$TEXT" ]] || FAIL "Empty LLM response"

PASS "LLM responded correctly"
echo "Response: $TEXT"
