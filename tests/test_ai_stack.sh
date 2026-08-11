#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)"
LAUNCHER="$ROOT_DIR/ai-stack"
SHIM="$ROOT_DIR/scripts/ai-stack"
TEST_DIR="$(mktemp -d)"
BIN_DIR="$TEST_DIR/bin"
LOG_FILE="$TEST_DIR/commands.log"
mkdir -p "$BIN_DIR"
trap 'rm -rf "$TEST_DIR"' EXIT

export AI_STACK_TEST_LOG="$LOG_FILE"
export PATH="$BIN_DIR:$PATH"

cat > "$BIN_DIR/docker" <<'EOF'
#!/usr/bin/env bash
set -euo pipefail
printf 'docker' >> "$AI_STACK_TEST_LOG"
printf ' %q' "$@" >> "$AI_STACK_TEST_LOG"
printf '\n' >> "$AI_STACK_TEST_LOG"
if [[ "${1:-}" == "inspect" ]]; then
  printf 'false\n'
fi
if [[ "${AI_STACK_TEST_FAIL_EXEC:-0}" == "1" ]]; then
  for arg in "$@"; do
    if [[ "$arg" == "exec" ]]; then
      exit 1
    fi
  done
fi
EOF

cat > "$BIN_DIR/curl" <<'EOF'
#!/usr/bin/env bash
set -euo pipefail
printf 'curl' >> "$AI_STACK_TEST_LOG"
printf ' %q' "$@" >> "$AI_STACK_TEST_LOG"
printf '\n' >> "$AI_STACK_TEST_LOG"
EOF

cat > "$BIN_DIR/nvidia-smi" <<'EOF'
#!/usr/bin/env bash
set -euo pipefail
printf 'nvidia-smi' >> "$AI_STACK_TEST_LOG"
printf ' %q' "$@" >> "$AI_STACK_TEST_LOG"
printf '\n' >> "$AI_STACK_TEST_LOG"
printf '0, Test GPU, 1 MiB, 2 MiB\n'
EOF
chmod +x "$BIN_DIR/docker" "$BIN_DIR/curl" "$BIN_DIR/nvidia-smi"

reset_log() { : > "$LOG_FILE"; }

fail() {
  printf 'FAIL: %s\n' "$1" >&2
  printf '%s\n' 'Fake command log:' >&2
  cat "$LOG_FILE" >&2
  exit 1
}

assert_contains() {
  local expected="$1"
  grep -F -- "$expected" "$LOG_FILE" >/dev/null || fail "missing literal: $expected"
}

assert_line() {
  local expected="$1"
  grep -Fx -- "$expected" "$LOG_FILE" >/dev/null || fail "missing exact line: $expected"
}

assert_not_contains() {
  local unexpected="$1"
  ! grep -F -- "$unexpected" "$LOG_FILE" >/dev/null || fail "unexpected literal: $unexpected"
}

run_launcher() {
  reset_log
  "$@"
}

compose_prefix="docker compose --project-name ai-os --project-directory $ROOT_DIR --env-file $ROOT_DIR/.env -f $ROOT_DIR/compose/base.yml -f $ROOT_DIR/compose/runtime.yml -f $ROOT_DIR/compose/memory.yml -f $ROOT_DIR/compose/jobs.yml -f $ROOT_DIR/compose/voice.yml -f $ROOT_DIR/compose/gpu.yml"
core_services="redis postgres qdrant rag-worker n8n portainer librechat librechat-mongo ollama ai-litellm ai-orchestrator ai-graph-memory ai-causal-engine ai-nats"

test_config_uses_canonical_project() {
  run_launcher "$LAUNCHER" config
  assert_line "$compose_prefix config -q"
}

test_core_is_limited_to_core_services() {
  run_launcher "$LAUNCHER" core
  assert_line "$compose_prefix up -d $core_services"
  local forbidden
  for forbidden in nginx media-router ai-stt ai-tts ai-detect ai-job-worker ai-hermes-vllm ai-code-vllm ai-vision comfyui; do
    assert_not_contains "up -d $forbidden"
  done
}

test_each_gpu_command_starts_only_its_target_without_dependencies() {
  local command profile service
  while read -r command profile service; do
    run_launcher "$LAUNCHER" "$command"
    assert_line "$compose_prefix --profile $profile up -d --no-deps $service"
  done <<'EOF'
hermes hermes-gpu ai-hermes-vllm
coder coder-gpu ai-code-vllm
vision vision ai-vision
EOF
}

test_comfy_starts_only_comfy_and_local_proxy() {
  run_launcher "$LAUNCHER" comfy
  assert_line "$compose_prefix --profile comfy-access up -d --no-deps comfyui comfyui-local-access"
  assert_not_contains "$compose_prefix --profile gen up -d --no-deps comfyui"
  assert_contains "curl -fsS --max-time 3 http://127.0.0.1:8188/"
}

test_video_starts_only_comfyui_then_worker_never_the_proxy() {
  run_launcher "$LAUNCHER" video
  assert_line "$compose_prefix stop ai-hermes-vllm"
  assert_line "$compose_prefix stop ai-code-vllm"
  assert_line "$compose_prefix stop ai-vision"
  assert_line "$compose_prefix stop comfyui-local-access"
  assert_line "$compose_prefix --profile gen up -d --no-deps comfyui"
  assert_line "$compose_prefix --profile gen up -d --no-deps ai-job-worker"
  assert_not_contains "up -d --no-deps comfyui comfyui-local-access"
  assert_not_contains "up -d --no-deps comfyui-local-access"
  local forbidden
  for forbidden in ai-hermes-vllm ai-code-vllm ai-vision ai-stt ai-tts ai-detect media-router; do
    assert_not_contains "up -d --no-deps $forbidden"
  done
  assert_not_contains "up -d $core_services"
}

test_video_readiness_failure_prevents_worker_start() {
  reset_log
  if AI_STACK_TEST_FAIL_EXEC=1 GPU_GEN_READY_TIMEOUT_SEC=0 "$LAUNCHER" video; then
    fail "expected ./ai-stack video to fail when ComfyUI never becomes ready"
  fi
  assert_not_contains "--no-deps ai-job-worker"
}

test_video_models_delegates_to_provisioner_without_compose() {
  reset_log
  local output
  if output="$("$LAUNCHER" video-models 2>&1)"; then
    fail "expected ./ai-stack video-models (missing preset) to exit non-zero"
  fi
  [[ "$output" == *"Usage: provision-video-models"* ]] \
    || fail "video-models did not delegate to scripts/provision-video-models"
  [[ -s "$LOG_FILE" ]] && fail "video-models must never invoke Docker Compose"
  return 0
}

test_video_models_rejects_invalid_argument_without_writing_anything() {
  reset_log
  if "$LAUNCHER" video-models bogus >/dev/null 2>&1; then
    fail "expected ./ai-stack video-models bogus to exit non-zero"
  fi
  [[ -s "$LOG_FILE" ]] && fail "video-models must never invoke Docker Compose"
  return 0
}

test_video_signing_init_delegates_without_compose() {
  reset_log
  local output
  output="$("$LAUNCHER" video-signing-init --help 2>&1)"
  [[ "$output" == *"Usage: init-c2pa"* ]] \
    || fail "video-signing-init did not delegate to scripts/init-c2pa"
  [[ -s "$LOG_FILE" ]] && fail "video-signing-init must never invoke Docker Compose"
  return 0
}

test_video_status_delegates_before_env_and_docker_preflight() {
  local isolated_root="$TEST_DIR/video-status-launcher"
  local status_log="$TEST_DIR/video-status.log"
  mkdir -p "$isolated_root/scripts"
  cp "$LAUNCHER" "$isolated_root/ai-stack"
  cat > "$isolated_root/scripts/video-status" <<'EOF'
#!/usr/bin/env bash
set -euo pipefail
printf 'video-status' > "$AI_STACK_VIDEO_STATUS_LOG"
for arg in "$@"; do
  printf ' %q' "$arg" >> "$AI_STACK_VIDEO_STATUS_LOG"
done
printf '\n' >> "$AI_STACK_VIDEO_STATUS_LOG"
printf 'READY video prerequisites: fast\n'
EOF
  chmod +x "$isolated_root/ai-stack" "$isolated_root/scripts/video-status"
  reset_log

  AI_STACK_VIDEO_STATUS_LOG="$status_log" "$isolated_root/ai-stack" video-status \
    >/dev/null

  grep -Fx 'video-status' "$status_log" >/dev/null \
    || fail "video-status did not delegate without arguments"
  [[ ! -e "$isolated_root/.env" ]] \
    || fail "isolated launcher unexpectedly has an .env"
  [[ ! -s "$LOG_FILE" ]] \
    || fail "video-status must never invoke Docker, curl, or nvidia-smi"
}

test_profile_commands_start_only_their_service_group() {
  local command profile services
  while IFS='|' read -r command profile services; do
    run_launcher "$LAUNCHER" "$command"
    assert_line "$compose_prefix --profile $profile up -d --no-deps $services"
  done <<'EOF'
voice|voice|ai-stt ai-tts
media|media|media-router
detect|detect|ai-detect
jobs|jobs|ai-job-worker
EOF
}

test_gpu_stop_is_non_destructive() {
  run_launcher "$LAUNCHER" gpu-stop
  assert_line "$compose_prefix stop ai-hermes-vllm ai-code-vllm ai-vision comfyui comfyui-local-access"
  assert_not_contains ' down'
  assert_not_contains ' rm'
  assert_not_contains ' prune'
  assert_not_contains ' --volumes'
}

test_compatibility_shim_reaches_launcher() {
  run_launcher "$SHIM" core
  assert_line "$compose_prefix up -d $core_services"
}

test_config_uses_canonical_project
test_core_is_limited_to_core_services
test_each_gpu_command_starts_only_its_target_without_dependencies
test_comfy_starts_only_comfy_and_local_proxy
test_video_starts_only_comfyui_then_worker_never_the_proxy
test_video_readiness_failure_prevents_worker_start
test_video_models_delegates_to_provisioner_without_compose
test_video_models_rejects_invalid_argument_without_writing_anything
test_video_signing_init_delegates_without_compose
test_video_status_delegates_before_env_and_docker_preflight
test_profile_commands_start_only_their_service_group
test_gpu_stop_is_non_destructive
test_compatibility_shim_reaches_launcher
printf 'PASS: ai-stack launcher behavior\n'
