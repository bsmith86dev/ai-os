# AGENTS.md — Working agreement for AI-assisted edits in `ai-os`

Read this before making changes. Active repository plans live under
`docs/superpowers/plans/`.

## What this repo is

A local-first AI OS for a Ryzen 9950X3D + RTX 5090 PC, running under WSL2 + Docker Compose. Goal: a self-hosted Jarvis covering LLM, voice, multimodal generation/detection, memory, and agents — no cloud dependency by default.

## Working principles

1. **Don't blindly rewrite.** Most components already exist. Prefer wiring + small surgical edits over green-field code.
2. **Small, reversible steps.** Every change leaves the stack in a runnable state and has an explicit rollback.
3. **Practical > perfect.** This is a single-node home rig. No Kubernetes, no microservice purity contests.
4. **Local-first.** A new feature must work with `OPENAI_API_KEY`/`ANTHROPIC_API_KEY` empty. External APIs are an opt-in.
5. **Don't churn what works.** LibreChat, the orchestrator's GPU controller, and the vLLM-Qwen2.5-VL service are currently load-bearing. Touch them only with a clear reason.

## Where things go

| You want to add… | Put it under… |
|---|---|
| A new LLM-backed agent | `orchestrator/agents/<name>.py` (pydantic-ai) |
| A tool an agent can call | `orchestrator/tools/<name>.py` + register in `tools/__init__.py` |
| A new model | LiteLLM `litellm.config.yaml` + warm cache via `/aios-add-model` |
| A new microservice (STT, TTS, detect…) | `services/<name>/` with its own `Dockerfile` + compose snippet under `compose/` |
| A new ComfyUI workflow | `comfyui/workflows/<name>.json` (not in `data/comfyui/`, which is runtime state) |
| A benchmark | `bench/<area>/test_<thing>.py` |
| A safety/red-team probe | `safety/redteam/` |
| Operational scripts | `scripts/` (not the repo root) |
| One-off / dated artifacts | `archive/` (never re-delete from `archive/` without explicit ask) |

## Hard rules

- **Never commit `.env`, `secrets/<keys>`, `data/`, `hf-cache/`, or `models/`.** They are git-ignored; respect that.
- **Never echo a secret value back to the user, into a log, or into a generated file.** Variable *names* only.
- **Never write to `secrets/`, `data/`, `models/`, or `hf-cache/` without an explicit user request that names the directory.**
- **GPU invariants:** at most one heavy-VRAM service active at a time. The orchestrator's `gpu_controller.py` is the only thing that schedules eviction. Don't add `gpus: all` to a new service without wiring it through the controller.
- **Consent gates:** any code path that clones a voice or a face must check `CONSENT_VOICE_CLONE=1` / `CONSENT_FACE_CLONE=1` *and* a per-subject consent token. There is no override.
- **Generated media is watermarked.** Phase 5's `safety/provenance.py` + C2PA manifest is mandatory for image/video/audio gen outputs that leave the local FS.
- **No `--no-verify`, no `git push --force` to `main`, no `git reset --hard` without explicit user approval.**

## RTX 5090 / Blackwell notes

- sm_120 architecture; needs **CUDA 12.8+** and **PyTorch ≥ 2.6** with `cu128` wheels.
- The current ComfyUI Dockerfile is pinned to `cu121` — it will not work as-is on the 5090. Rebuild planned in Phase 2.
- vLLM `:latest` should pick up Blackwell support; pin the digest once verified working.
- Ollama auto-detects driver; ensure host driver ≥ 555.x.

## Branch & commit hygiene

- Preserve the existing history on `main`; use small milestone commits so
  operational changes and their documentation do not drift apart.
- Before any commit that touches Compose: `./ai-stack config` must exit 0.
- Commit messages follow conventional commits (`feat:`, `fix:`, `chore:`, `refactor:`, `docs:`).

## How AI-assisted edits should be staged

1. Make the change.
2. Show the diff.
3. Wait for the user to read the relevant new/changed files before staging.
4. Only stage files the user has acknowledged.
5. Never use `git add -A` or `git add .` on this repo — name files explicitly.

## Subagents (defined in `.codex/agents/`)

- `architecture-planner` — proposes module/file layouts before code
- `local-ai-runtime-researcher` — model/driver/CUDA compat research
- `security-and-safety-reviewer` — endpoint, secret, consent audits
- `infra-iac-planner` — compose/Traefik/Ansible deltas
- `codebase-refactorer` — surgical refactors with tests
- `test-and-benchmark-reviewer` — bench suites & coverage

## Slash commands (defined in `.claude/commands/`)

- `/aios-status` — stack health snapshot
- `/aios-bench` — latency benchmarks
- `/aios-add-agent <name>` — scaffold a new pydantic-ai agent
- `/aios-add-model <id>` — register a model in LiteLLM + warm cache
- `/aios-archive-cruft` — move curated stale files to `archive/`

## Pointers

- Selective-service plan: [docs/superpowers/plans/2026-07-31-selective-service-management.md](docs/superpowers/plans/2026-07-31-selective-service-management.md)
- Architecture: [ARCHITECTURE.md](ARCHITECTURE.md)
- Compose launcher: [ai-stack](ai-stack), which loads the canonical six files under [compose/](compose/)
- Orchestrator entry: [orchestrator/](orchestrator/)
