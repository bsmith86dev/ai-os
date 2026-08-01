# Generate Intent Classifier Integration Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Port bare-prompt intent inference onto current `main` without waking a heavy GPU model merely to classify a request.

**Architecture:** Add a pure, conservative classifier in `orchestrator/generate_intent.py`. It recognizes only command-shaped image/video requests and defaults everything else to chat. `POST /v1/generate` uses it only when `type` is omitted; explicit callers keep their existing behavior, and inferred chat defaults to CPU-backed `local-llm`.

**Tech Stack:** Python 3.10, FastAPI, Pydantic, pytest, FastAPI TestClient, `unittest.mock`.

## Global Constraints

- Do not change Compose, model caches, GPU-controller ownership, jobs, or media services.
- Intent classification must not call LiteLLM, Ollama, vLLM, or any external service.
- Ambiguous prompts default to `chat`; incidental words such as “image” or “video” must not trigger generation.
- Explicit `type` bypasses classification.
- Inferred chat uses `local-llm`, which remains on the CPU lane.
- Image/video continue through the existing job submission branches unchanged.

---

### Task 1: Pure conservative intent classifier

**Files:**
- Create: `orchestrator/generate_intent.py`
- Create: `tests/test_generate_intent.py`

**Interfaces:**
- Produces: `classify_generate_intent(prompt: str) -> Literal["chat", "image", "video"]`

- [ ] **Step 1: Write failing classifier tests**

```python
import pytest

from orchestrator.generate_intent import classify_generate_intent


@pytest.mark.parametrize("prompt", [
    "draw me a cat",
    "generate an image of a mountain",
    "create a logo for my project",
])
def test_generation_commands_classify_as_image(prompt):
    assert classify_generate_intent(prompt) == "image"


@pytest.mark.parametrize("prompt", [
    "make a video of the ocean",
    "create an animation of a robot",
    "animate this character walking",
])
def test_generation_commands_classify_as_video(prompt):
    assert classify_generate_intent(prompt) == "video"


@pytest.mark.parametrize("prompt", [
    "what is image compression?",
    "tell me how to make a video",
    "write a poem about mountains",
    "",
])
def test_ambiguous_or_informational_prompts_default_to_chat(prompt):
    assert classify_generate_intent(prompt) == "chat"
```

- [ ] **Step 2: Run RED tests**

Run: `python3 -m pytest -q tests/test_generate_intent.py`

Expected: collection fails because `orchestrator.generate_intent` does not exist.

- [ ] **Step 3: Implement the classifier**

```python
import re
from typing import Literal

GenerateIntent = Literal["chat", "image", "video"]


def classify_generate_intent(prompt: str) -> GenerateIntent:
    text = " ".join(prompt.lower().split())
    if not text:
        return "chat"
    if re.match(r"^(animate\b|(?:make|create|generate|produce)\b.*\b(?:video|animation|clip)\b)", text):
        return "video"
    if re.match(r"^(?:draw|paint|illustrate)\b", text):
        return "image"
    if re.match(r"^(?:make|create|generate|design|produce)\b.*\b(?:image|picture|photo|illustration|logo|poster|wallpaper|artwork)\b", text):
        return "image"
    if re.match(r"^(?:an?\s+)?(?:video|animation|clip)\s+of\b", text):
        return "video"
    if re.match(r"^(?:an?\s+)?(?:image|picture|photo|illustration)\s+of\b", text):
        return "image"
    return "chat"
```

- [ ] **Step 4: Run GREEN tests**

Run: `python3 -m pytest -q tests/test_generate_intent.py`

Expected: all classifier cases pass.

---

### Task 2: Integrate classifier with `/v1/generate`

**Files:**
- Modify: `orchestrator/main.py`
- Create: `orchestrator/tests/conftest.py`
- Create: `orchestrator/tests/test_generate.py`

**Interfaces:**
- Consumes: `classify_generate_intent(prompt: str)` from Task 1.
- Preserves: `_chat_dispatch(req: ChatRequest, user_message: str)` and existing job branches.

- [ ] **Step 1: Write failing endpoint tests**

Tests must cover:

```python
def test_generate_without_type_or_prompt_returns_400(): ...
def test_bare_image_prompt_submits_existing_image_job(): ...
def test_bare_video_prompt_submits_existing_video_job(): ...
def test_bare_chat_prompt_routes_to_cpu_local_llm(): ...
def test_explicit_type_bypasses_classification(): ...
def test_explicit_chat_still_calls_chat_dispatch_with_user_text(): ...
```

Use plain `TestClient(main.app)` so startup hooks do not connect to live NATS/Qdrant. Patch only the existing boundary operations (`bus.submit` and `route`), not the classifier behavior under test.

- [ ] **Step 2: Run RED endpoint tests**

Run: `python3 -m pytest -q orchestrator/tests/test_generate.py`

Expected: bare prompts fail validation because `GenerateRequest.type` is still required, and explicit chat exposes the existing `_chat_dispatch` arity bug.

- [ ] **Step 3: Implement minimal endpoint integration**

Make `GenerateRequest.type` optional. Add `_extract_user_message(messages)` and use it from both chat endpoints. At the start of `unified_generate`:

```python
req_type = req.type
if req_type is None:
    if not req.prompt:
        raise HTTPException(400, "type is required unless prompt is set")
    req_type = classify_generate_intent(req.prompt)
```

For inferred chat, synthesize missing fields without changing explicit values:

```python
model = req.model or "local-llm"
messages = req.messages or [{"role": "user", "content": req.prompt}]
chat_req = ChatRequest(model=model, messages=messages, stream=False)
return await _chat_dispatch(chat_req, _extract_user_message(messages))
```

Use `req_type` in the existing image/video/unknown branches; do not rewrite job construction or submission.

- [ ] **Step 4: Run GREEN endpoint and focused routing tests**

Run: `python3 -m pytest -q orchestrator/tests/test_generate.py tests/test_generate_intent.py tests/test_model_routing.py tests/test_gpu_controller.py`

Expected: all tests pass without live Docker, NATS, Qdrant, LiteLLM, Ollama, or GPU access.

---

### Task 3: Documentation and final verification

**Files:**
- Modify: `docs/superpowers/specs/2026-07-01-generate-intent-classifier-design.md`
- Modify: `docs/superpowers/plans/2026-07-01-generate-intent-classifier.md`
- Modify: `docs/GETTING_STARTED.md`

- [ ] **Step 1: Mark the July plan superseded and update the design**

Document that the earlier Hermes classifier predates on-demand GPU eviction. The integrated classifier is deterministic, local, conservative, and defaults inferred chat to CPU `local-llm`.

- [ ] **Step 2: Add an exact bare-prompt example**

```bash
curl -s http://127.0.0.1:8001/v1/generate \
  -H 'content-type: application/json' \
  -d '{"prompt":"draw me a small robot"}' | jq .
```

- [ ] **Step 3: Run full verification**

```bash
python3 -m pytest -q tests orchestrator/tests
bash tests/test_ai_stack.sh
python3 -m py_compile orchestrator/main.py orchestrator/generate_intent.py
./ai-stack config
git diff --check
```

Expected: all tests and commands exit 0; no heavy GPU service starts.

- [ ] **Step 4: Present the complete diff before staging**

Stage only files explicitly acknowledged by the user. Recommended commit message:

```text
feat(orchestrator): infer generation intent without waking the GPU
```
