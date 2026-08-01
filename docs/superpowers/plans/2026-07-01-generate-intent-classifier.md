# /v1/generate Intent Classifier Implementation Plan

> **Superseded (2026-08-01):** This plan would use `local-hermes` to classify
> every untyped request, which conflicts with the stack's on-demand GPU
> invariant. The implementation follows
> `docs/superpowers/plans/2026-08-01-integrate-generate-intent-classifier.md`
> and uses a deterministic, GPU-free classifier instead. This file remains as
> historical design context.

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Let `POST /v1/generate` accept a bare `{"prompt": "..."}` and infer whether it's a chat, image, or video request, instead of requiring the caller to already know and specify `type`.

**Architecture:** A new `_classify_intent(prompt)` helper in `orchestrator/main.py` calls the existing `route()` LiteLLM helper (already handles GPU-lane acquisition) with a one-word classification prompt against `local-hermes`, and `unified_generate` calls it only when `type` is omitted. All existing dispatch (image → NATS job, video → NATS job stub, chat → synchronous) is unchanged. Along the way, fixes a pre-existing arity bug in `unified_generate`'s chat branch (`_chat_dispatch` is called with one argument but requires two) that sits directly in the code this plan touches.

**Tech Stack:** FastAPI, pydantic, `requests` (existing `route()` helper), pytest + FastAPI TestClient + `unittest.mock` for tests.

## Global Constraints

- No changes to `services/job-worker`, `orchestrator/jobs/`, or any compose file — this spec is scoped to `orchestrator/main.py` only (per `docs/superpowers/specs/2026-07-01-generate-intent-classifier-design.md`).
- Voice/audio classification is explicitly out of scope.
- Ambiguous classification must default to `"chat"`, never `"image"`/`"video"` (safe default — never silently triggers a GPU-heavy job on a misread).
- Tests must not require a live NATS/Qdrant/LiteLLM/GPU stack — mock `route()` and `bus.submit()`.

---

## File Structure

- **Modify: `orchestrator/main.py`** — add `_extract_user_message()`, fix the `_chat_dispatch` call in `unified_generate`, add `_classify_intent()`, make `GenerateRequest.type` optional, wire classification into `unified_generate`.
- **Create: `orchestrator/requirements-dev.txt`** — test-only dependencies (`pytest`, `httpx`), kept separate from the production `requirements.txt` used to build the container image.
- **Create: `orchestrator/tests/conftest.py`** — puts `orchestrator/` on `sys.path` so tests can `import main` the same way it resolves inside its container (sibling-relative imports like `from agents import AGENTS`).
- **Create: `orchestrator/tests/test_generate.py`** — all tests for this plan.

---

### Task 1: Fix `_chat_dispatch` arity bug + set up test infrastructure

**Files:**
- Create: `orchestrator/requirements-dev.txt`
- Create: `orchestrator/tests/conftest.py`
- Create: `orchestrator/tests/test_generate.py`
- Modify: `orchestrator/main.py:234-239` (add `_extract_user_message`, use it in both call sites)
- Modify: `orchestrator/main.py:137-153` (`chat()` — use the new helper)
- Modify: `orchestrator/main.py:821-829` (`unified_generate`'s chat branch — fix the bug)

**Interfaces:**
- Produces: `_extract_user_message(messages: list) -> str` — used by Task 3 too (no new call sites needed there, but it's available).

- [ ] **Step 1: Install test dependencies**

```bash
cd /home/workbench/ai-os && cat > orchestrator/requirements-dev.txt <<'EOF'
pytest
httpx
EOF
pip install -r orchestrator/requirements.txt -r orchestrator/requirements-dev.txt
```

- [ ] **Step 2: Create the pytest path-setup conftest**

Create `orchestrator/tests/conftest.py`:

```python
"""Ensure orchestrator/ is importable as the top-level package root for tests.

main.py uses sibling-relative imports (`from agents import AGENTS`, etc.)
that match how it runs inside its container -- this puts orchestrator/ on
sys.path so `import main` resolves the same way under pytest.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
```

- [ ] **Step 3: Write the failing regression test for the arity bug**

Create `orchestrator/tests/test_generate.py`:

```python
"""Tests for POST /v1/generate."""
from unittest.mock import patch

from fastapi.testclient import TestClient

import main

# No `with` block: Starlette's TestClient only runs @app.on_event("startup")
# (which connects to real NATS/Qdrant) when used as a context manager. Plain
# instantiation skips it, so these tests never need a live stack.
client = TestClient(main.app)


def _fake_route_response(content: str):
    return {"choices": [{"message": {"role": "assistant", "content": content}}]}


def test_generate_explicit_chat_type_dispatches_correctly():
    with patch.object(main, "route", return_value=_fake_route_response("hi there")):
        resp = client.post("/v1/generate", json={
            "type": "chat",
            "model": "local-hermes",
            "messages": [{"role": "user", "content": "hello"}],
        })
    assert resp.status_code == 200
    assert resp.json()["choices"][0]["message"]["content"] == "hi there"
```

- [ ] **Step 4: Run the test to verify it fails**

```bash
cd /home/workbench/ai-os && python -m pytest orchestrator/tests/test_generate.py -v
```

Expected: FAIL — `resp.status_code == 200` fails because the endpoint currently returns 500 (unhandled `TypeError: _chat_dispatch() missing 1 required positional argument: 'user_message'`).

- [ ] **Step 5: Add `_extract_user_message` and fix both call sites**

In `orchestrator/main.py`, find this exact block (currently lines 234-239):

```python
def _response_text(response) -> str:
    """Best-effort extraction of the assistant's content from a chat response."""
    try:
        return response["choices"][0]["message"]["content"] or ""
    except (KeyError, IndexError, TypeError):
        return ""
```

Replace it with (adds a new function immediately after, keeps `_response_text` unchanged):

```python
def _response_text(response) -> str:
    """Best-effort extraction of the assistant's content from a chat response."""
    try:
        return response["choices"][0]["message"]["content"] or ""
    except (KeyError, IndexError, TypeError):
        return ""


def _extract_user_message(messages: list) -> str:
    """Extract text content from the last message in a chat history.

    Handles both plain string content and the list-of-parts shape (used
    when a message includes non-text content alongside text, e.g. images).
    """
    if not messages:
        return ""
    last = messages[-1]
    if not isinstance(last, dict):
        return ""
    content = last.get("content", "") or ""
    if isinstance(content, list):
        return " ".join(
            p.get("text", "") for p in content
            if isinstance(p, dict) and p.get("type") == "text"
        )
    return content
```

Now find this exact block in `chat()` (currently lines 138-153):

```python
@app.post("/v1/chat/completions")
async def chat(req: ChatRequest):
    user_message = ""
    if req.messages:
        last = req.messages[-1]
        if isinstance(last, dict):
            content = last.get("content", "") or ""
            if isinstance(content, list):
                user_message = " ".join(
                    p.get("text", "") for p in content
                    if isinstance(p, dict) and p.get("type") == "text"
                )
            else:
                user_message = content

    t0 = time.perf_counter()
    response = await _chat_dispatch(req, user_message)
```

Replace it with:

```python
@app.post("/v1/chat/completions")
async def chat(req: ChatRequest):
    user_message = _extract_user_message(req.messages)

    t0 = time.perf_counter()
    response = await _chat_dispatch(req, user_message)
```

Now find this exact block in `unified_generate` (currently lines 821-829):

```python
    if req.type == "chat":
        # Synchronous chat path — use existing router.
        if not req.model or not req.messages:
            raise HTTPException(400, "chat requires model and messages")
        return await _chat_dispatch(ChatRequest(
            model=req.model,
            messages=req.messages,
            stream=False,
        ))
```

Replace it with:

```python
    if req.type == "chat":
        # Synchronous chat path — use existing router.
        if not req.model or not req.messages:
            raise HTTPException(400, "chat requires model and messages")
        chat_req = ChatRequest(model=req.model, messages=req.messages, stream=False)
        return await _chat_dispatch(chat_req, _extract_user_message(req.messages))
```

- [ ] **Step 6: Run the test to verify it passes**

```bash
cd /home/workbench/ai-os && python -m pytest orchestrator/tests/test_generate.py -v
```

Expected: PASS

- [ ] **Step 7: Commit**

```bash
cd /home/workbench/ai-os && git add orchestrator/main.py orchestrator/requirements-dev.txt orchestrator/tests/conftest.py orchestrator/tests/test_generate.py
git commit -m "fix(orchestrator): unified_generate chat branch missing _chat_dispatch arg

Pre-existing bug: unified_generate's chat branch called _chat_dispatch()
with one argument, but it requires (req, user_message) -- a TypeError on
every /v1/generate chat request. Extracted the existing inline
user-message extraction from chat() into a shared _extract_user_message()
helper and used it at both call sites.

Also adds test infrastructure (pytest + FastAPI TestClient, mocking route()
and NATS so no live stack is needed) ahead of the intent-classifier work."
```

---

### Task 2: Add `_classify_intent` helper

**Files:**
- Modify: `orchestrator/main.py` (add `_classify_intent`, immediately after `_extract_user_message`)
- Modify: `orchestrator/tests/test_generate.py` (append tests)

**Interfaces:**
- Consumes: `route(model, messages, gpu_lane, stream, ...) -> dict` (existing, `orchestrator/main.py:267`), `_response_text(response) -> str` (existing, `orchestrator/main.py:234`).
- Produces: `_classify_intent(prompt: str) -> str`, returning exactly one of `"chat"`, `"image"`, `"video"` — Task 3 calls this directly.

- [ ] **Step 1: Write the failing tests**

Append to `orchestrator/tests/test_generate.py`:

```python
def test_classify_intent_image():
    with patch.object(main, "route", return_value=_fake_route_response("image")):
        assert main._classify_intent("draw me a cat") == "image"


def test_classify_intent_video():
    with patch.object(main, "route", return_value=_fake_route_response("video")):
        assert main._classify_intent("make a video of a sunset") == "video"


def test_classify_intent_chat():
    with patch.object(main, "route", return_value=_fake_route_response("chat")):
        assert main._classify_intent("what's the capital of France?") == "chat"


def test_classify_intent_defaults_to_chat_when_ambiguous():
    with patch.object(main, "route", return_value=_fake_route_response("unsure, could be anything")):
        assert main._classify_intent("hmm") == "chat"


def test_classify_intent_calls_local_hermes_on_llm_lane():
    with patch.object(main, "route", return_value=_fake_route_response("chat")) as mock_route:
        main._classify_intent("hello")
    args, kwargs = mock_route.call_args
    assert args[0] == "local-hermes"
    assert kwargs["gpu_lane"] == "LLM"
    assert kwargs["stream"] is False
```

- [ ] **Step 2: Run tests to verify the new ones fail**

```bash
cd /home/workbench/ai-os && python -m pytest orchestrator/tests/test_generate.py -v
```

Expected: the 5 new tests FAIL with `AttributeError: module 'main' has no attribute '_classify_intent'`; the Task 1 test still PASSes.

- [ ] **Step 3: Implement `_classify_intent`**

In `orchestrator/main.py`, find the `_extract_user_message` function added in Task 1 and add this immediately after it (before `_sse_error_frames`):

```python
def _classify_intent(prompt: str) -> str:
    """Classify a free-text prompt as "chat", "image", or "video".

    Calls the resident local-hermes model via the existing `route()` helper.
    Defaults to "chat" if the response doesn't clearly match one of the
    three keywords -- chat is always available and never triggers a
    GPU-heavy image/video job on a misread.
    """
    classification_prompt = (
        "Classify the following user request as exactly one word: "
        "chat, image, or video. Reply with only that one word.\n\n"
        f"Request: {prompt}"
    )
    response = route(
        "local-hermes",
        [{"role": "user", "content": classification_prompt}],
        gpu_lane="LLM",
        stream=False,
    )
    text = _response_text(response).lower()
    for keyword in ("image", "video", "chat"):
        if keyword in text:
            return keyword
    return "chat"
```

- [ ] **Step 4: Run tests to verify they pass**

```bash
cd /home/workbench/ai-os && python -m pytest orchestrator/tests/test_generate.py -v
```

Expected: PASS (6 tests total)

- [ ] **Step 5: Commit**

```bash
cd /home/workbench/ai-os && git add orchestrator/main.py orchestrator/tests/test_generate.py
git commit -m "feat(orchestrator): add _classify_intent helper for /v1/generate

Classifies a free-text prompt as chat/image/video via the resident
local-hermes model, reusing the existing route() helper (GPU-lane
acquisition included). Defaults to chat when ambiguous -- never silently
triggers a GPU-heavy job on a misread. Not yet wired into the endpoint."
```

---

### Task 3: Wire classification into `unified_generate`

**Files:**
- Modify: `orchestrator/main.py:65-71` (`GenerateRequest.type` becomes optional)
- Modify: `orchestrator/main.py` (`unified_generate` body — resolve type via classification, synthesize chat fields from a bare prompt)
- Modify: `orchestrator/tests/test_generate.py` (append endpoint-level tests)

**Interfaces:**
- Consumes: `_classify_intent(prompt: str) -> str` (Task 2), `_extract_user_message(messages: list) -> str` (Task 1).

- [ ] **Step 1: Write the failing tests**

Append to `orchestrator/tests/test_generate.py`:

```python
from unittest.mock import AsyncMock


def test_generate_missing_type_and_prompt_returns_400():
    resp = client.post("/v1/generate", json={})
    assert resp.status_code == 400


def test_generate_infers_image_from_bare_prompt():
    with patch.object(main, "route", return_value=_fake_route_response("image")), \
         patch.object(main, "bus") as mock_bus:
        mock_bus.submit = AsyncMock(return_value="job-456")
        resp = client.post("/v1/generate", json={"prompt": "draw me a dragon"})
    assert resp.status_code == 200
    body = resp.json()
    assert body["type"] == "image"
    assert body["status"] == "queued"


def test_generate_infers_video_from_bare_prompt():
    with patch.object(main, "route", return_value=_fake_route_response("video")), \
         patch.object(main, "bus") as mock_bus:
        mock_bus.submit = AsyncMock(return_value="job-789")
        resp = client.post("/v1/generate", json={"prompt": "make a video of the ocean"})
    assert resp.status_code == 200
    body = resp.json()
    assert body["type"] == "video"
    assert body["status"] == "queued"


def test_generate_infers_chat_and_synthesizes_messages():
    with patch.object(main, "route", side_effect=[
        _fake_route_response("chat"),   # classification call
        _fake_route_response("Paris"),  # actual chat completion
    ]) as mock_route:
        resp = client.post("/v1/generate", json={"prompt": "what's the capital of France?"})
    assert resp.status_code == 200
    assert resp.json()["choices"][0]["message"]["content"] == "Paris"
    # Second call is the real chat dispatch, using the synthesized defaults.
    second_args, _ = mock_route.call_args_list[1]
    assert second_args[0] == "local-hermes"
    assert second_args[1] == [{"role": "user", "content": "what's the capital of France?"}]


def test_generate_explicit_type_skips_classification():
    with patch.object(main, "route") as mock_route, \
         patch.object(main, "bus") as mock_bus:
        mock_bus.submit = AsyncMock(return_value="job-999")
        resp = client.post("/v1/generate", json={"type": "image", "prompt": "a cat"})
    assert resp.status_code == 200
    # route() is never called for an explicit image type -- classification
    # must be skipped entirely.
    mock_route.assert_not_called()
```

- [ ] **Step 2: Run tests to verify the new ones fail**

```bash
cd /home/workbench/ai-os && python -m pytest orchestrator/tests/test_generate.py -v
```

Expected: `test_generate_missing_type_and_prompt_returns_400`, `test_generate_infers_image_from_bare_prompt`, `test_generate_infers_video_from_bare_prompt`, `test_generate_infers_chat_and_synthesizes_messages` FAIL (422 from pydantic validation, since `type` is still required) or otherwise don't match expected behavior. `test_generate_explicit_type_skips_classification` and all prior tests PASS.

- [ ] **Step 3: Make `type` optional on `GenerateRequest`**

In `orchestrator/main.py`, find this exact block (currently lines 65-71):

```python
class GenerateRequest(BaseModel):
    type: str  # "chat", "image", or "video"
    model: str | None = None  # for chat
    messages: list | None = None  # for chat
    prompt: str | None = None  # for image/video
    workflow: str | None = None  # for image (default: sd15_txt2img.json)
    seed: int | None = None  # for image
```

Replace it with:

```python
class GenerateRequest(BaseModel):
    type: str | None = None  # "chat", "image", or "video" -- inferred from `prompt` when omitted
    model: str | None = None  # for chat
    messages: list | None = None  # for chat
    prompt: str | None = None  # for image/video, or bare chat text when type is omitted
    workflow: str | None = None  # for image (default: sd15_txt2img.json)
    seed: int | None = None  # for image
```

- [ ] **Step 4: Wire classification into `unified_generate`**

Find the full `unified_generate` function (after Task 1's fix, its chat branch now builds `chat_req` and calls `_extract_user_message`). Replace the entire function body with:

```python
@app.post("/v1/generate")
async def unified_generate(req: GenerateRequest):
    """Unified entry point for generation requests.

    Body: { type: "chat|image|video", ... } -- type is optional; when
    omitted, it's inferred from `prompt` via `_classify_intent`.
    - chat: model, messages (synchronous, returns completion inline).
            If only `prompt` is given, synthesizes messages from it and
            defaults model to "local-hermes".
    - image: prompt, workflow, seed (async, returns job_id and status)
    - video: prompt, ... (async, stub: returns job_id with error status)
    """
    req_type = req.type
    if req_type is None:
        if not req.prompt:
            raise HTTPException(400, "type is required unless prompt is set (used for classification)")
        req_type = _classify_intent(req.prompt)

    if req_type == "chat":
        # Synchronous chat path — use existing router.
        model = req.model
        messages = req.messages
        if not model or not messages:
            if not req.prompt:
                raise HTTPException(400, "chat requires model and messages, or a bare prompt")
            model = model or "local-hermes"
            messages = messages or [{"role": "user", "content": req.prompt}]
        chat_req = ChatRequest(model=model, messages=messages, stream=False)
        return await _chat_dispatch(chat_req, _extract_user_message(messages))

    elif req_type == "image":
        # Async image job.
        if not req.prompt:
            raise HTTPException(400, "image requires prompt")
        job = Job(
            id=str(uuid.uuid4()),
            type=JobType.IMAGE,
            status=JobStatus.QUEUED,
            params={
                "prompt": req.prompt,
                "workflow": req.workflow or "sd15_txt2img.json",
                "seed": req.seed,
            },
            created_at=datetime.utcnow(),
            updated_at=datetime.utcnow(),
        )
        try:
            await bus.submit(job)
            return {
                "job_id": job.id,
                "status": "queued",
                "type": "image",
            }
        except Exception as e:
            log_event("job_submit_failed", job_id=job.id, error=str(e))
            raise HTTPException(502, f"job submission failed: {e}")

    elif req_type == "video":
        # Async video job (stubbed).
        if not req.prompt:
            raise HTTPException(400, "video requires prompt")
        job = Job(
            id=str(uuid.uuid4()),
            type=JobType.VIDEO,
            status=JobStatus.QUEUED,
            params={"prompt": req.prompt},
            created_at=datetime.utcnow(),
            updated_at=datetime.utcnow(),
        )
        try:
            await bus.submit(job)
            return {
                "job_id": job.id,
                "status": "queued",
                "type": "video",
            }
        except Exception as e:
            log_event("job_submit_failed", job_id=job.id, error=str(e))
            raise HTTPException(502, f"job submission failed: {e}")

    else:
        raise HTTPException(400, f"unknown request type: {req_type}")
```

- [ ] **Step 5: Run tests to verify they all pass**

```bash
cd /home/workbench/ai-os && python -m pytest orchestrator/tests/test_generate.py -v
```

Expected: PASS (11 tests total)

- [ ] **Step 6: Run the full orchestrator test suite once more to confirm no regressions**

```bash
cd /home/workbench/ai-os && python -m pytest orchestrator/tests/ -v
```

Expected: all PASS, 0 failures.

- [ ] **Step 7: Verify `docker compose config -q` still passes**

```bash
cd /home/workbench/ai-os && set -a && source .env && set +a && docker compose config -q && echo CONFIG_OK
```

Expected: `CONFIG_OK` (this task touches no compose files, but CLAUDE.md requires this check before any commit).

- [ ] **Step 8: Commit**

```bash
cd /home/workbench/ai-os && git add orchestrator/main.py orchestrator/tests/test_generate.py
git commit -m "feat(orchestrator): infer /v1/generate intent from a bare prompt

type is now optional on GenerateRequest -- when omitted, _classify_intent
resolves it from prompt via local-hermes before falling through to the
existing chat/image/video dispatch logic (unchanged). Explicit type still
skips classification entirely, so all prior callers are unaffected.

Completes docs/superpowers/specs/2026-07-01-generate-intent-classifier-design.md."
```

---

## Post-plan note

`ai-media-stack/media-router` and `ai-media-stack/hunyuanvideo` remain untouched, parked for their own future sub-projects (real video generation backend, and — if ever needed — folding voice into this same classifier).
