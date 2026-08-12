# Polished Content Quality Profile Implementation Plan

> **For Codex:** REQUIRED SUB-SKILL: Use `superpowers:subagent-driven-development`
> to implement this plan task by task, with a fresh implementation subagent and
> review checkpoint for each bounded task. Follow `AGENTS.md`: show each
> milestone diff and wait for user acknowledgement before staging exact paths.

**Goal:** Add an opt-in, resumable `polished` content-pipeline profile with
consent-gated XTTS narration, cinematic Flux anchors, and a bounded number of
Wan 2.2 image-conditioned hero shots while preserving the current fast path.

**Architecture:** Keep profile selection and resume state in the host-side
content-pipeline modules. Batch polished narration through a new
`VOICE_CLONE` GPU lane, then submit all visual work through the existing async
job system and `IMAGEGEN` lane. Add a separate `quality-i2v` video contract that
reuses the existing Wan 2.2 model but accepts only a validated ComfyUI output
reference produced by the preceding Flux anchor job.

**Tech stack:** Python 3.10+, SQLite, FastAPI/Pydantic, Requests, Docker Compose,
NATS job worker, ComfyUI API workflows, ffmpeg/ffprobe, pytest, Bash launcher
tests.

**Design:**
[`docs/superpowers/specs/2026-08-12-polished-content-quality-design.md`](../specs/2026-08-12-polished-content-quality-design.md)

## Global constraints

- Work only under `/home/workbench/ai-os`.
- Never print `.env` values, the consent HMAC key, or the consent token.
- Do not write to `data/`, `secrets/`, `models/`, or `hf-cache/` until the
  matching manual checkpoint is explicitly approved.
- Do not download models automatically. `quality-i2v` reuses the existing
  `quality` model artifacts.
- Do not start XTTS, ComfyUI, Hermes, or any other heavy GPU service during
  automated tasks.
- Keep `fast` as the CLI default and preserve existing run behavior.
- No public ports. XTTS remains bound only to `127.0.0.1:8005`.
- Before every Compose-touching commit, run `./ai-stack config`.
- Never use `git add .` or `git add -A`; stage only acknowledged paths.
- Stop and show the milestone diff before staging.

---

## Milestone 1: Profile and persistence foundation

### Task 1: Add immutable quality-profile contracts

**Files:**

- Create: `scripts/content_pipeline/profiles.py`
- Create: `tests/test_content_pipeline_profiles.py`
- Modify: `scripts/content_pipeline/__init__.py`

**Step 1: Write failing registry tests**

Cover these exact contracts:

```python
def test_fast_is_the_default_compatibility_profile():
    profile = profiles.get_profile("fast")
    assert profile.narration_backend == "kokoro"
    assert profile.image_workflow == "sdxl_txt2img.json"
    assert profile.hero_video_preset == "fast"


def test_polished_resolves_replaceable_backends():
    profile = profiles.get_profile("polished")
    assert profile.narration_backend == "xtts-v2"
    assert profile.voice_profile_id == "self_natural"
    assert profile.image_workflow == "flux_cinematic_16x9.json"
    assert profile.hero_video_preset == "quality-i2v"
    assert profile.prompt_contract_version == "cinematic-photoreal-v1"
    assert (profile.canvas_width, profile.canvas_height) == (1280, 720)


def test_unknown_profile_fails_closed():
    with pytest.raises(ValueError, match="unknown quality profile"):
        profiles.get_profile("future-model")


def test_registry_records_are_immutable():
    with pytest.raises(FrozenInstanceError):
        profiles.PROFILES["fast"].canvas_width = 1
```

**Step 2: Run the focused test and confirm RED**

```bash
pytest -q tests/test_content_pipeline_profiles.py
```

Expected: import failure because `content_pipeline.profiles` does not exist.

**Step 3: Implement the smallest registry**

Create a frozen `QualityProfile` dataclass and immutable `PROFILES` mapping.
Include only fields required by the approved design:

```python
name
narration_backend
voice_profile_id
image_workflow
hero_video_preset
prompt_contract_version
canvas_width
canvas_height
hero_window_size
```

Do not place token paths, HMAC data, or runtime secrets in the tracked
registry.

**Step 4: Run focused tests and import compilation**

```bash
pytest -q tests/test_content_pipeline_profiles.py
python3 -m py_compile scripts/content_pipeline/profiles.py
```

Expected: PASS.

### Task 2: Add transactional profile/progress schema migration

**Files:**

- Modify: `scripts/content_pipeline/db.py`
- Modify: `tests/test_content_pipeline_db.py`

**Step 1: Write failing migration and round-trip tests**

Test both a new database and a manually-created legacy schema. The legacy test
must create the pre-change `runs` and `scenes` tables directly, insert a
completed and an incomplete scene, then call `db.connect()`.

Required assertions:

```python
assert run["quality_profile"] == "fast"
assert run["narration_backend"] == "kokoro"
assert run["image_workflow"] == "sdxl_txt2img.json"
assert run["hero_video_preset"] == "fast"
assert run["prompt_contract_version"] == "legacy-v1"

assert completed["narration_status"] == "done"
assert completed["anchor_status"] == "done"
assert completed["subtitle_status"] == "done"
assert incomplete["narration_status"] == "pending"
```

Also prove:

- `PRAGMA user_version` advances exactly once;
- reconnect is idempotent;
- existing paths/status values remain byte-for-byte unchanged;
- migration failure rolls back rather than leaving half-added state; and
- `create_run(..., quality_profile=...)` snapshots resolved backend fields.

**Step 2: Confirm RED**

```bash
pytest -q tests/test_content_pipeline_db.py
```

Expected: new-column/profile assertions fail.

**Step 3: Implement additive migration**

Keep legacy columns for compatibility. Add to `runs`:

```text
quality_profile
narration_backend
voice_profile_id
image_workflow
hero_video_preset
prompt_contract_version
```

Add to `scenes`:

```text
narration_status
subtitle_status
anchor_status
motion_status
anchor_job_id
motion_job_id
anchor_path
motion_path
anchor_ref_json
visual_seed
hero_motion
motion_style
```

Use a transaction plus `PRAGMA user_version`; inspect `PRAGMA table_info`
before each additive `ALTER TABLE`. Backfill legacy rows from their existing
paths without deleting or rewriting any artifact. Expand the scene-update
allowlist to the exact new columns.

**Step 4: Update run creation call sites**

Modify `scripts/run-content-pipeline` only enough to pass the selected profile
snapshot into `db.create_run`. Resume must use the stored profile.

**Step 5: Run focused regression**

```bash
pytest -q \
  tests/test_content_pipeline_profiles.py \
  tests/test_content_pipeline_db.py \
  tests/test_run_content_pipeline.py
```

Expected: PASS, including all legacy fast-path tests.

### Task 3: Add CLI selection and resume mismatch protection

**Files:**

- Modify: `scripts/run-content-pipeline`
- Modify: `tests/test_run_content_pipeline.py`
- Modify: `docs/GETTING_STARTED.md`

**Step 1: Write failing CLI tests**

Prove:

- omitted `--quality-profile` stores `fast`;
- `--quality-profile polished` stores the resolved polished snapshot;
- an unknown profile exits 2 before creating a run;
- `--resume RUN_ID` uses the stored profile when the flag is omitted; and
- `--resume RUN_ID --quality-profile fast` rejects a persisted polished run
  before any stage HTTP call.

Use a sentinel stage function that raises if resume mismatch reaches runtime.

**Step 2: Confirm RED**

```bash
pytest -q tests/test_run_content_pipeline.py -k 'quality_profile or resume_profile'
```

**Step 3: Implement CLI behavior**

Use `choices=profiles.PROFILES` but distinguish “flag omitted” from an explicit
value during resume. Do not permit a backend override in this task.

**Step 4: Document the non-operational command contract**

Add examples for default fast and opt-in polished invocation. Mark polished as
not runtime-ready until later milestones.

**Step 5: Verify Milestone 1**

```bash
pytest -q \
  tests/test_content_pipeline_profiles.py \
  tests/test_content_pipeline_db.py \
  tests/test_run_content_pipeline.py
git diff --check
```

**Milestone 1 review gate:** Show the complete diff. After acknowledgement,
stage only the files above and suggest:

```text
feat: add persisted content quality profiles
```

---

## Milestone 2: Consent-gated cloned narration

### Task 4: Add fail-closed voice-profile loading and status checks

**Files:**

- Create: `scripts/content_pipeline/voice_profiles.py`
- Create: `scripts/voice-profile-status`
- Create: `tests/test_content_pipeline_voice_profiles.py`
- Modify: `safety/consent.py` only if a reusable decode/metadata helper is
  required; do not weaken `verify()`.

**Step 1: Write failing safety tests**

Build all fixtures under `tmp_path`; never use the real profile or `.env`.
Cover:

- valid profile fields and exact allowed use classification;
- profile/token mode rejects group/world access;
- reference must be a regular file beneath the configured profile root;
- root/component/final symlinks fail closed;
- malformed JSON, unknown fields, missing token, empty token, and controls fail;
- WAV must be mono PCM, 6-15 seconds, and 16/24-bit at 24-48 kHz;
- HMAC variable names may be reported, values never are;
- expired, wrong-reference, or malformed tokens are rejected; and
- diagnostic output never contains token/HMAC sentinel values.

Use descriptor-bound traversal (`openat`/`O_NOFOLLOW` and `fstat`) for the
profile root, profile JSON, reference, and token. Snapshot the opened reference
bytes used for token verification so a path swap cannot validate one file and
send another.

**Step 2: Confirm RED**

```bash
pytest -q tests/test_content_pipeline_voice_profiles.py
```

**Step 3: Implement the loader and read-only status command**

`profile.json` schema:

```json
{
  "version": 1,
  "subject_id": "self-natural",
  "backend": "xtts-v2",
  "language": "en",
  "delivery_style": "natural-conversational-documentary",
  "reference": "reference.wav",
  "token": "consent.token",
  "use_classification": "local-noncommercial-evaluation"
}
```

The command reads only named `.env` keys with a strict data parser—never
`source`/`eval`—and never prints values. It performs no Docker, GPU, network,
model, token-mint, or filesystem write.

**Step 4: Verify**

```bash
pytest -q tests/test_content_pipeline_voice_profiles.py
python3 -m py_compile scripts/content_pipeline/voice_profiles.py
python3 -m py_compile scripts/voice-profile-status
```

### Task 5: Add XTTS narration client without implicit fallback

**Files:**

- Modify: `scripts/content_pipeline/narration.py`
- Modify: `tests/test_content_pipeline_narration.py`

**Step 1: Write failing multipart tests**

Assert that cloned synthesis:

- posts to `/v1/audio/speech-clone`;
- sends `text`, `language`, and token as multipart fields;
- sends the already-opened reference snapshot, not a path reopened after
  validation;
- writes through a same-directory temporary file and `os.replace()` only after
  a successful response;
- deletes partial temporary output on failure;
- probes the final duration; and
- never logs token, sample bytes, raw request body, or HMAC values.

Keep all existing Kokoro tests unchanged.

**Step 2: Confirm RED**

```bash
pytest -q tests/test_content_pipeline_narration.py
```

**Step 3: Implement explicit backend functions**

Keep `synthesize_scene_audio()` as the Kokoro compatibility entry point. Add a
separate `synthesize_cloned_scene_audio(...)`. Do not catch clone errors and do
not call Kokoro from the clone function.

**Step 4: Verify**

```bash
pytest -q \
  tests/test_content_pipeline_narration.py \
  tests/test_content_pipeline_voice_profiles.py
```

### Task 6: Add the optional launcher contract and VOICE_CLONE GPU lane

**Files:**

- Modify: `ai-stack`
- Modify: `compose/voice-clone.yml`
- Modify: `orchestrator/gpu_controller.py`
- Modify: `tests/test_ai_stack.sh`
- Modify: `tests/test_gpu_controller.py`
- Modify: `docs/runbook.md`

**Step 1: Write failing launcher tests**

Add a separately constructed optional Compose prefix consisting of the
canonical six files plus `compose/voice-clone.yml`. Prove:

- `voice-clone-config` validates the optional merged project only;
- `voice-profile-status` delegates to the read-only checker before Docker
  preflight and never prints configured values;
- `voice-clone-prepare` creates only `ai-tts-clone`, never starts it;
- `voice-clone` stops competing heavy services, starts only `ai-tts-clone`,
  and waits on `127.0.0.1:8005/healthz`;
- none of these commands starts dependencies or publishes a non-loopback port;
- `gpu-stop` still stops `ai-tts-clone` without `down`, `rm`, or volume flags;
- failures never print environment values.

**Step 2: Write failing controller tests**

Extend lane parametrization with:

```python
"VOICE_CLONE": (
    "ai-tts-clone",
    "http://ai-tts-clone:8000/healthz",
    "GPU_VOICE_READY_TIMEOUT_SEC",
    300,
)
```

Prove it stops HERMES/CODER/VISION/ComfyUI, starts only XTTS, and reports
`./ai-stack voice-clone` if the prepared container is missing. When the final
voice lease is released, expired, or reaped, XTTS stops immediately and
`active` becomes `None`. A stale voice cleanup must not stop a newer lane.

**Step 3: Confirm RED**

```bash
bash tests/test_ai_stack.sh
pytest -q tests/test_gpu_controller.py
```

**Step 4: Implement launcher and controller changes**

Do not add `compose/voice-clone.yml` to the canonical `COMPOSE` array. Add a
separate optional array derived from it. Keep the existing localhost port.
Treat XTTS as managed rather than an unstartable legacy-only container, while
retaining it in every heavy-service stop set. Dispatch `voice-profile-status`
to `scripts/voice-profile-status` before Docker preflight; the checker performs
its own `.env` presence validation without echoing values.

**Step 5: Validate both Compose contracts**

```bash
./ai-stack config
CONSENT_VOICE_CLONE=1 \
AIOS_CONSENT_HMAC_KEY=compose-validation-only \
  ./ai-stack voice-clone-config
bash tests/test_ai_stack.sh
pytest -q tests/test_gpu_controller.py
git diff --check
```

The process-local placeholder above validates interpolation without reading,
printing, or changing the real HMAC value. These commands validate
configuration only; do not build or start containers.

### Task 7: Batch polished narration with a bounded host lease

**Files:**

- Create: `scripts/content_pipeline/gpu_lease.py`
- Create: `tests/test_content_pipeline_gpu_lease.py`
- Modify: `scripts/run-content-pipeline`
- Modify: `tests/test_run_content_pipeline.py`

**Step 1: Write failing lease tests**

Use fake HTTP and a deterministic heartbeat clock. Prove acquire, heartbeat,
read-only validity checks, fenced release in `finally`, cancellation cleanup,
and failure when a lease is lost. Never use a real orchestrator.

**Step 2: Write failing stage-order/resume tests**

For a three-scene polished run, assert the exact sequence:

```text
all XTTS calls
all subtitle calls
all anchor submissions
all hero submissions
assembly
```

At this milestone hero submissions may remain a stub for later tasks, but no
asset submission may occur before the voice lease is released. Prove completed
narration survives an anchor failure and resume never repeats it. Prove fast
still follows its current compatibility path.

**Step 3: Implement the polished narration pass**

Acquire one `VOICE_CLONE` lease for all missing cloned narration. Persist each
successful WAV/duration immediately. Release in `finally`; allow errors to
propagate. Run subtitles after the voice lease is gone.

**Step 4: Verify Milestone 2**

```bash
pytest -q \
  tests/test_content_pipeline_voice_profiles.py \
  tests/test_content_pipeline_narration.py \
  tests/test_content_pipeline_gpu_lease.py \
  tests/test_run_content_pipeline.py \
  tests/test_gpu_controller.py
bash tests/test_ai_stack.sh
./ai-stack config
git diff --check
```

**Milestone 2 review gate:** Request a proactive
`security-and-safety-reviewer` audit of biometric data, token handling,
localhost exposure, lease cleanup, and audit logs. Resolve all blocking
findings, show the complete diff, and wait for acknowledgement. Suggested
commit:

```text
feat: add consent-gated cloned narration
```

---

## Milestone 3: Cinematic still foundation

### Task 8: Add the polished storyboard and cinematic prompt contract

**Files:**

- Create: `orchestrator/agents/storyboard_polished.py`
- Create: `scripts/content_pipeline/cinematic.py`
- Create: `tests/test_content_pipeline_cinematic.py`
- Modify: `scripts/content_pipeline/storyboard.py`
- Modify: `orchestrator/agents/__init__.py` if explicit import registration is
  required by the existing registry pattern
- Modify: `tests/test_content_pipeline_storyboard.py`
- Modify: `tests/test_content_pipeline_agents.py`

**Step 1: Write failing contract tests**

The polished storyboard scene adds a strict `visual_spec` object:

```json
{
  "subject": "...",
  "action": "...",
  "environment": "...",
  "shot_size": "wide|medium|close",
  "camera_angle": "...",
  "lens": "...",
  "lighting": "...",
  "palette": "...",
  "texture": "...",
  "continuity_anchor": "...",
  "motion_intent": "none|ambient|subject|camera",
  "hero_candidate": true
}
```

Reject missing/extra keys, wrong primitive types, controls, empty values, and
invalid enum values. Fast parsing remains byte-compatible and strips extras as
today.

Test that the compiler:

- produces deterministic positive and negative prompts;
- includes every structured field exactly once;
- does not merely append repeated “cinematic/highly detailed” boilerplate;
- chooses at most one hero candidate per three-scene window;
- returns stable 32-bit seeds derived from run ID, scene index, and profile
  version; and
- assigns a deterministic bounded motion style to non-hero stills.

**Step 2: Confirm RED**

```bash
pytest -q \
  tests/test_content_pipeline_cinematic.py \
  tests/test_content_pipeline_storyboard.py \
  tests/test_content_pipeline_agents.py
```

**Step 3: Implement a separate polished agent**

Do not modify the fast agent prompt. The driver selects
`/v1/agents/storyboard-polished/run` only for polished runs. Persist compiled
prompt, seed, hero flag, motion style, and contract version before any job is
submitted.

**Step 4: Verify**

```bash
pytest -q \
  tests/test_content_pipeline_cinematic.py \
  tests/test_content_pipeline_storyboard.py \
  tests/test_content_pipeline_agents.py \
  tests/test_run_content_pipeline.py
```

### Task 9: Add a curated 16:9 Flux workflow and deterministic anchor jobs

**Files:**

- Create: `comfyui/workflows/flux_cinematic_16x9.json`
- Modify: `comfyui/workflows/README.md`
- Modify: `orchestrator/tools/imagegen.py`
- Modify: `services/job-worker/worker.py`
- Modify: `tests/test_image_files.py`
- Modify: `tests/test_video_worker.py`
- Modify: `scripts/content_pipeline/assets.py`
- Modify: `tests/test_content_pipeline_assets.py`
- Modify: `scripts/run-content-pipeline`
- Modify: `tests/test_run_content_pipeline.py`

**Step 1: Write failing workflow and request tests**

Prove the new workflow:

- has an exact curated node set;
- reuses `flux1-dev.safetensors`, existing Flux encoders, and `ae.safetensors`;
- renders exactly 1280x720 with batch size one;
- exposes only prompt/seed as job-scoped substitutions; and
- has a unique output prefix without adding any model file.

Update image job results to include a validated `output_refs` list containing
only `{filename, subfolder}`. Reject path separators, absolute paths, `..`,
controls, and non-output types.

**Step 2: Confirm RED**

```bash
pytest -q \
  tests/test_image_files.py \
  tests/test_video_worker.py \
  tests/test_content_pipeline_assets.py
```

**Step 3: Implement anchor submission**

Polished scenes always submit an image job first with the persisted seed and
`flux_cinematic_16x9.json`. Persist `anchor_job_id` before polling and
`anchor_path`/`anchor_ref_json` after success. A timeout retains the live job;
a terminal failure clears only its job ID and retains completed narration.

**Step 4: Verify Milestone 3**

```bash
pytest -q \
  tests/test_image_files.py \
  tests/test_video_worker.py \
  tests/test_content_pipeline_assets.py \
  tests/test_content_pipeline_cinematic.py \
  tests/test_run_content_pipeline.py
./ai-stack config
git diff --check
```

**Milestone 3 review gate:** Show the complete diff and wait for acknowledgement.
Suggested commit:

```text
feat: add cinematic polished image profile
```

---

## Milestone 4: Selective anchor-conditioned hero motion

### Task 10: Add a fixed `quality-i2v` request and workflow contract

**Files:**

- Create: `comfyui/workflows/wan22_i2v_quality_api.json`
- Modify: `comfyui/workflows/README.md`
- Modify: `orchestrator/video_requests.py`
- Modify: `orchestrator/main.py`
- Modify: `services/job-worker/video_presets.py`
- Modify: `services/job-worker/worker.py`
- Modify: `tests/test_video_requests.py`
- Modify: `tests/test_video_presets.py`
- Modify: `tests/test_video_worker.py`

**Step 1: Write failing API validation tests**

The public job request accepts `source_image` only for `quality-i2v`:

```json
{
  "type": "video",
  "prompt": "...",
  "preset": "quality-i2v",
  "seed": 123,
  "source_image": {
    "filename": "aios_flux_00001_.png",
    "subfolder": ""
  }
}
```

Prove:

- `fast` and `quality` remain unchanged and reject `source_image`;
- `quality-i2v` requires exactly one source descriptor;
- filename is a basename and subfolder is a safe relative path;
- absolute paths, traversal, separators in filename, controls, unknown keys,
  symlink-like escape forms, and non-string fields are rejected before NATS;
- caller-supplied workflow names remain forbidden; and
- normalized params are identical through `/v1/generate` and `/v1/jobs`.

**Step 2: Write failing graph tests**

The new curated graph must reuse the existing quality model/encoder/VAE and add
exactly one `LoadImageOutput` node. Assert:

```python
graph[load_node]["class_type"] == "LoadImageOutput"
graph[latent_node]["inputs"]["start_image"] == [load_node, 0]
```

`build_workflow()` substitutes only prompt, seed, job-scoped output prefix, and
the validated output reference. Keep existing strict graph validation.

**Step 3: Confirm RED**

```bash
pytest -q \
  tests/test_video_requests.py \
  tests/test_video_presets.py \
  tests/test_video_worker.py
```

**Step 4: Implement without duplicating models**

Add `quality-i2v` as a third execution preset pointing to the same Wan 2.2
files as `quality`. Do not alter the model manifest or provisioning download
set. Build the ComfyUI input value from the validated descriptor using its
output-folder annotation; never accept a host path from the caller.

**Step 5: Verify**

```bash
pytest -q \
  tests/test_video_requests.py \
  tests/test_video_presets.py \
  tests/test_video_worker.py \
  tests/test_video_provenance.py
```

### Task 11: Connect completed anchors to bounded hero jobs

**Files:**

- Modify: `scripts/content_pipeline/assets.py`
- Modify: `tests/test_content_pipeline_assets.py`
- Modify: `scripts/run-content-pipeline`
- Modify: `tests/test_run_content_pipeline.py`

**Step 1: Write failing integration tests**

For polished scenes:

- every scene submits one anchor job first;
- only persisted hero scenes submit `quality-i2v`;
- the video request uses the exact persisted anchor output reference and seed;
- maximum hero count is `ceil(scene_count / 3)` and at most one per contiguous
  three-scene window;
- a hero timeout preserves `motion_job_id` for resume;
- a terminal failure clears only `motion_job_id`;
- non-hero `asset_path` resolves to `anchor_path` and `media_type=image`;
- hero `asset_path` resolves to `motion_path` and `media_type=video`; and
- already-completed anchors are never regenerated after hero failure.

**Step 2: Confirm RED**

```bash
pytest -q \
  tests/test_content_pipeline_assets.py \
  tests/test_run_content_pipeline.py -k 'polished or hero or anchor'
```

**Step 3: Implement the visual batch**

Let the existing worker acquire/release IMAGEGEN per job; it already keeps
ComfyUI warm through its idle timer. The host pipeline must not acquire a
second IMAGEGEN lease around those requests. Persist every external job ID
before polling.

**Step 4: Verify**

```bash
pytest -q \
  tests/test_content_pipeline_assets.py \
  tests/test_run_content_pipeline.py \
  tests/test_gpu_controller.py
```

### Task 12: Add restrained deterministic still motion

**Files:**

- Modify: `scripts/content_pipeline/assembly.py`
- Modify: `tests/test_content_pipeline_assembly.py`

**Step 1: Write failing filter-contract tests**

Cover `hold`, `slow_push`, `pan_left`, and `pan_right`. Assert:

- final frames are exactly 1280x720, SAR 1, and 30 fps;
- zoom is bounded to the approved small range;
- crop coordinates remain in bounds;
- the style is explicit input, not randomly selected during assembly;
- videos continue using aspect-preserving scale/pad; and
- no filter contains `scale=1280:720` without aspect preservation unless it is
  followed by a crop from an already aspect-fitted frame.

Retain existing real-ffmpeg subtitle/path tests.

**Step 2: Confirm RED**

```bash
pytest -q tests/test_content_pipeline_assembly.py
```

**Step 3: Implement filter builders**

Build ffmpeg filters as pure functions and pass persisted `motion_style` from
each scene. Do not add nondeterministic randomness to assembly.

**Step 4: Verify Milestone 4**

```bash
pytest -q \
  tests/test_content_pipeline_assembly.py \
  tests/test_content_pipeline_assets.py \
  tests/test_video_requests.py \
  tests/test_video_presets.py \
  tests/test_video_worker.py \
  tests/test_run_content_pipeline.py
./ai-stack config
git diff --check
```

**Milestone 4 review gate:** Request code-quality and security review of the
new source-image boundary and path validation. Resolve blockers, show the full
diff, and wait for acknowledgement. Suggested commit:

```text
feat: add anchor-conditioned hero video
```

---

## Milestone 5: Documentation, verification, and bounded runtime proof

### Task 13: Complete operator documentation and non-operational preflight

**Files:**

- Modify: `README.md`
- Modify: `ARCHITECTURE.md`
- Modify: `docs/GETTING_STARTED.md`
- Modify: `docs/runbook.md`
- Modify: `docs/superpowers/specs/2026-08-12-polished-content-quality-design.md`
  only if implementation review produces an approved design correction
- Create: `tests/test_polished_content_docs.py`

**Step 1: Write failing documentation-contract tests**

Assert exact presence of:

- fast and polished start/resume examples;
- `voice-profile-status`, `voice-clone-config`, `voice-clone-prepare`, and
  shutdown commands;
- localhost-only XTTS warning;
- consent-token binding/expiry instructions without example secret values;
- XTTS non-commercial restriction and commercial-backend follow-up;
- model prerequisite commands that do not download automatically;
- runtime artifact/proof locations; and
- troubleshooting for missing container, rejected consent, lost GPU lease,
  missing Flux/Wan prerequisites, and I2V source rejection.

**Step 2: Confirm RED, update docs, then verify**

```bash
pytest -q tests/test_polished_content_docs.py
bash tests/test_ai_stack.sh
./ai-stack config
CONSENT_VOICE_CLONE=1 \
AIOS_CONSENT_HMAC_KEY=compose-validation-only \
  ./ai-stack voice-clone-config
git diff --check
```

Do not run `voice-profile-status` against the real profile until the manual
credential/token checkpoint is approved.

### Task 14: Run the full automated verification gate

**Files:** none unless a real regression is found.

**Step 1: Run focused suites**

```bash
pytest -q \
  tests/test_content_pipeline_profiles.py \
  tests/test_content_pipeline_db.py \
  tests/test_content_pipeline_voice_profiles.py \
  tests/test_content_pipeline_narration.py \
  tests/test_content_pipeline_gpu_lease.py \
  tests/test_content_pipeline_cinematic.py \
  tests/test_content_pipeline_storyboard.py \
  tests/test_content_pipeline_assets.py \
  tests/test_content_pipeline_assembly.py \
  tests/test_run_content_pipeline.py \
  tests/test_gpu_controller.py \
  tests/test_video_requests.py \
  tests/test_video_presets.py \
  tests/test_video_worker.py \
  tests/test_video_provenance.py \
  tests/test_polished_content_docs.py
bash tests/test_ai_stack.sh
```

**Step 2: Run the repository suite**

```bash
pytest -q
./ai-stack config
git diff --check
git status --short --branch
```

Expected: all tests pass; only acknowledged milestone files are modified.

**Step 3: Request final static reviews**

- `security-and-safety-reviewer`: biometric data, consent, secrets, source-image
  path boundary, localhost exposure, provenance, failure cleanup.
- `test-and-benchmark-reviewer`: migration, resume, lease, job idempotence,
  ffmpeg, and runtime-checkpoint adequacy.

Resolve blocking findings and rerun the affected suites.

### Task 15: Manual checkpoint A — configure and evaluate XTTS

**Requires explicit user approval before any action in this task.** This task
may read/write the approved
`data/content/voice-profiles/self_natural/` directory, validate named `.env`
variables without printing values, mint the sample-bound token, build/rebuild
only `ai-tts-clone`, and start/stop GPU services as approved.

Ordered procedure:

1. Confirm `reference.wav` hash/format again.
2. Check only whether `CONSENT_VOICE_CLONE` equals `1` and whether
   `AIOS_CONSENT_HMAC_KEY` is non-empty; never print either value.
3. If either setting requires change, stop and request explicit credential
   change approval. Do not generate or rotate the HMAC key automatically.
4. Create `profile.json` and mint `consent.token` with mode 0600 using the
   approved one-year expiry and non-commercial scope.
5. Run `./ai-stack voice-profile-status self_natural`.
6. Run `./ai-stack voice-clone-config`.
7. Build/rebuild only `ai-tts-clone` if required and explicitly approved.
8. Prepare/start XTTS, synthesize the fixed evaluation passage, probe the WAV,
   and present it for user listening.
9. Stop all heavy GPU services and show `./ai-stack gpu-status`.

Do not proceed until the user approves the voice sample.

### Task 16: Manual checkpoint B — bounded visual comparisons

**Requires explicit user approval before GPU/model action.**

1. Run read-only prerequisite status. Do not provision missing Flux or quality
   files without separate approval.
2. Rebuild only services whose tracked source changed: expected
   `ai-orchestrator` and `ai-job-worker`; rebuild ComfyUI only if the existing
   bind-mounted workflow cannot be picked up without it.
3. Generate a small fixed-seed SDXL-versus-Flux comparison set.
4. Present images and obtain subjective anchor approval.
5. Submit exactly one `quality-i2v` job from the approved Flux anchor.
6. Verify input reference, seed, output properties, hash, and provenance.
7. Stop all heavy GPU workloads and show status.

Do not proceed until the user approves the visual direction.

### Task 17: Manual checkpoint C — bounded three-scene polished proof

**Requires explicit approval to write new runtime artifacts under
`data/content/`, start the named services, and use the GPU.**

1. Capture initial `./ai-stack status` and `./ai-stack gpu-status`.
2. Start only required CPU services and the prepared optional XTTS service.
3. Run a fixed, local, three-scene `--quality-profile polished` pipeline.
4. Capture stage transitions showing HERMES -> VOICE_CLONE -> IMAGEGEN without
   overlap.
5. Verify SQLite profile/progress state, no duplicate job submissions, output
   streams, resolution, fps, duration, hashes, subtitles, provenance, and
   source-anchor linkage.
6. Exercise one safe resume checkpoint without regenerating completed voice or
   anchors.
7. Present the MP4 and runtime proof for user review.
8. Stop all heavy GPU workloads and verify with Docker state plus `nvidia-smi`.

Runtime data remains git-ignored. Record only non-sensitive proof metadata in
documentation after user approval.

### Task 18: Final milestone review and commit

Run the full automated gate again after any runtime-found corrections. Show all
tracked diffs and the final status before staging. Suggested final tracked
milestone commit:

```text
docs: record polished content pipeline proof
```

Do not push or open a pull request unless the user explicitly requests it.

---

## Future backlog recorded by this plan

These items require separate brainstorming/specification and are not part of
implementation:

1. Evaluate commercially usable local voice-cloning models before monetized
   publishing.
2. Benchmark current image, image-to-video, motion-control, identity-consistency,
   and lip-sync models for RTX 5090 compatibility, quality, VRAM, licensing,
   ComfyUI support, latency, and duplicate storage.
3. Add discovery, scheduling, n8n orchestration, publishing, analytics, and the
   learning loop only after the polished profile is accepted.
