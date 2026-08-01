#!/usr/bin/env bash
set -Eeuo pipefail
PASS(){ echo -e "✅  $1"; }
FAIL(){ echo -e "❌  $1"; exit 1; }
STEP(){ echo -e "\n🔹 $1"; }

BASE="$HOME/ai-os"
cd "$BASE"

STEP "0) Router readiness"
./wait-router-ready.sh >/dev/null || FAIL "Router not ready"

STEP "1) LLM"
./test-llm.sh | sed -n '1,40p'
PASS "LLM test executed"

STEP "2) Image"
./test-image.sh | sed -n '1,60p'
PASS "Image test executed"

STEP "3) Audio"
./test-audio.sh | sed -n '1,60p'
PASS "Audio test executed"

STEP "4) Memory"
./phase3-test-memory.sh | sed -n '1,120p'
PASS "Memory test executed"

echo -e "\n🎉 CORE VERIFIED (LLM + IMAGE + AUDIO + MEMORY)"
