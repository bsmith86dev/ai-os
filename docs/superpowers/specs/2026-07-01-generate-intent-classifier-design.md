# Intent classifier for POST /v1/generate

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

2. **New helper `_classify_intent(prompt: str) -> str`**, returning one of
   `"chat"`, `"image"`, `"video"`:
   - Calls the existing `route("local-hermes", messages, gpu_lane="LLM",
     stream=False)` helper with a short classification prompt (single
     user message asking for a one-word classification).
   - Parses the completion text for one of the three keywords (case
     insensitive substring match, first match wins).
   - Defaults to `"chat"` if the response doesn't clearly match — this is
     the safe default: it never silently triggers a GPU-heavy image/video
     job on a misread, and chat is always available.
   - No structured output / guided decoding — plain text parsing is
     proportionate for a convenience feature, not a safety-critical path.

3. **`unified_generate` calls `_classify_intent` when `req.type` is `None`**
   and `req.prompt` is set, then falls through to the *existing* per-type
   branches unchanged.

4. **Shape reconciliation for the chat branch:** today, chat requires
   `model` + `messages` (a list); image/video take a bare `prompt` string.
   If classification resolves to `"chat"` and the caller only supplied
   `prompt` (no `model`/`messages`), synthesize:
   - `messages = [{"role": "user", "content": prompt}]`
   - `model = "local-hermes"` (the resident default, matches
     `GRAPH_LLM_MODEL`'s existing local-first default elsewhere in the repo)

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

- Unit-level: `_classify_intent` against a handful of representative
  prompts ("draw me a...", "write a poem about...", "make a video of...",
  and an ambiguous one) — assert the expected bucket, and assert the
  ambiguous case falls back to `"chat"`.
- Integration: `POST /v1/generate` with only `{"prompt": ...}` for each of
  the three intents, asserting the same behavior as the existing explicit-
  `type` tests (image returns `{job_id, status: queued, type: image}`;
  video returns the same shape then fails via the worker's existing stub;
  chat returns an inline completion).
