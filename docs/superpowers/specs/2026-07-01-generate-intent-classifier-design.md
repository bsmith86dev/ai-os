# Intent classifier for POST /v1/generate

> **Implementation note (2026-08-01):** The original proposal used a live
> `local-hermes` request for classification. The integrated design instead uses
> a conservative, deterministic classifier so intent detection never starts a
> GPU workload. See
> `docs/superpowers/plans/2026-08-01-integrate-generate-intent-classifier.md`.

## Context

`orchestrator/main.py` already implements a unified generation dispatcher:
`POST /v1/generate` accepts `{type: "chat"|"image"|"video", ...}` and routes to
the right backend — chat is served synchronously via the existing `route()`
helper (LiteLLM + GPU lane acquisition), image is enqueued as a NATS
JetStream job that `services/job-worker` picks up and dispatches to the
already-integrated `services/comfyui`, and video is enqueued but fails fast
with a clean "not implemented" error (no video backend exists yet — see the
separate HunyuanVideo sub-project). `GET /v1/jobs/{job_id}` already exists
for polling job status.

This came out of untangling `ai-media-stack/` — an earlier, abandoned
attempt at a "media-router" service that duplicated this dispatch/job-status
machinery in a disconnected, non-GPU-coordinated standalone service. That
duplication is being retired; this spec covers the one piece of its vision
that doesn't already exist: **inferring intent from a free-text prompt**,
instead of requiring the caller to already know and specify `type`.

## Goal

A caller can `POST /v1/generate` with just `{"prompt": "..."}` and have the
system infer whether it's a chat message, an image request, or a video
request — without duplicating any of the existing dispatch, job, or GPU
coordination logic.

## Design

1. **`GenerateRequest.type` becomes optional** (`str | None = None`).

2. **New helper `classify_generate_intent(prompt: str) -> str`** in
   `orchestrator/generate_intent.py`, returning one of `"chat"`, `"image"`,
   `"video"`:
   - Uses narrow, command-shaped rules for explicit image and video requests.
   - Does not call a model, service, network, or GPU.
   - Defaults to `"chat"` when the request is incidental, quoted, or
     ambiguous. This avoids silently launching a GPU-heavy media job.

3. **`unified_generate` calls `classify_generate_intent` when `req.type` is
   `None`** and `req.prompt` is set, then falls through to the *existing*
   per-type branches unchanged.

4. **Shape reconciliation for the chat branch:** today, chat requires
   `model` + `messages` (a list); image/video take a bare `prompt` string.
   If classification resolves to `"chat"` and the caller only supplied
   `prompt` (no `model`/`messages`), synthesize:
   - `messages = [{"role": "user", "content": prompt}]`
   - `model = "local-llm"` (the CPU-backed default, so classification and
     ordinary inferred chat do not wake a heavy GPU service)

5. **Everything downstream is untouched.** No changes to `services/job-worker`,
   `orchestrator/jobs/`, `GET /v1/jobs/{job_id}`, or any compose file. This
   is purely a classification shim in front of dispatch logic that already
   works.

## Out of scope (explicitly deferred)

- **Voice/audio classification.** `/v1/voice/turn` already exists as a
  separate endpoint with different semantics (conversational turn vs.
  one-shot generation); folding it into this classifier is a follow-up,
  not part of this change.
- **Real video generation.** The video branch keeps failing fast with
  "not implemented" until the HunyuanVideo sub-project lands a real backend.
- **`ai-media-stack/media-router` and `ai-media-stack/hunyuanvideo`** are
  untouched by this change; they remain parked for later sub-projects.

## Testing

- Unit-level: `classify_generate_intent` against representative direct,
  incidental, quoted, and ambiguous prompts. Assert direct media commands
  route correctly and everything uncertain falls back to `"chat"`.
- Integration: `POST /v1/generate` with only `{"prompt": ...}` for each of
  the three intents, asserting the same behavior as the existing explicit-
  `type` tests (image returns `{job_id, status: queued, type: image}`;
  video returns the same shape then fails via the worker's existing stub;
  chat returns an inline completion). Also assert explicit `type` bypasses
  inference and inferred chat defaults to `local-llm`.
