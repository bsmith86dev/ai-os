# On-Demand Text-to-Video Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use
> `superpowers:subagent-driven-development` to execute this plan task-by-task,
> with specification and code-quality review after each implementation task.
> Use `superpowers:test-driven-development` for every behavior change and
> `superpowers:verification-before-completion` before each milestone review.

**Goal:** Add local, asynchronous text-to-video generation with fast and
quality Wan presets while keeping the CPU stack available and ensuring ComfyUI
is the only heavy GPU workload started for video jobs.

**Architecture:** The existing `/v1/generate` and `/v1/jobs` APIs enqueue video
jobs in NATS. The CPU-only job worker validates a fixed preset, obtains the
existing `IMAGEGEN` lease, starts ComfyUI through the GPU controller, submits a
curated native ComfyUI workflow, then visibly watermarks, C2PA-signs, verifies,
and publishes the result. Cancellation is stored in the existing job record.
After the last `IMAGEGEN` lease is released, the GPU controller stops ComfyUI
after a 120-second generation-safe idle timer; it never restores the previous
GPU workload.

**Tech Stack:** Python 3.12, FastAPI, Pydantic, NATS JetStream/KV, Docker
Compose, ComfyUI native Wan nodes, FFmpeg, c2patool, Bash, pytest.

**Approved design:**
`docs/superpowers/specs/2026-08-02-on-demand-text-to-video-design.md`

## Global constraints

- Work only inside `/home/workbench/ai-os`.
- Never print `.env` values or secret contents.
- Preserve all databases, volumes, bind-mounted runtime data, credentials, and
  working services.
- The only approved runtime writes are model files under
  `data/comfyui/ComfyUI/models/`, generated outputs under the existing ComfyUI
  output tree, provenance events under the existing memory data tree, and the
  local signing identity under `secrets/c2pa/`.
- Model and identity writes happen only when the user explicitly invokes their
  launcher commands. They never happen during image build, Compose startup, or
  tests.
- Never delete or recreate model files, output files, secrets, volumes, or
  databases. A checksum mismatch stops with an error and leaves the file in
  place.
- Do not alter firewall, DNS, Cloudflare, nginx public routing, or Windows
  settings. Do not publish a service beyond localhost.
- `orchestrator/gpu_controller.py` remains the only runtime GPU eviction and
  scheduling authority. At most one heavy workload is active.
- Do not stage, commit, or push. At each milestone, show the diff, wait for the
  user to review the changed files, and provide the suggested commit message.
- Before every user commit that touches Compose, run `./ai-stack config`.
- Do not download the real models or run real generation until the final
  explicitly approved runtime checkpoint.

## File map

- Modify `orchestrator/jobs/models.py`: cancellation states.
- Modify `orchestrator/jobs/bus.py`: revision-safe cancellation transition.
- Modify `orchestrator/main.py`: normalized video parameters and cancel API.
- Create `orchestrator/video_requests.py`: one API-side validation policy.
- Create `tests/test_video_requests.py`: request and cancellation contracts.
- Create `comfyui/workflows/wan21_t2v_fast_api.json`: curated 832x480 native
  Wan 2.1 graph.
- Create `comfyui/workflows/wan22_t2v_quality_api.json`: curated 1280x704
  native Wan 2.2 graph.
- Create `services/job-worker/video_presets.py`: immutable preset registry and
  safe graph substitution.
- Create `tests/test_video_presets.py`: graph and model contract tests.
- Create `services/job-worker/video.py`: ComfyUI submission, polling,
  cancellation, output containment, and result construction.
- Modify `services/job-worker/worker.py`: bounded heartbeat and guaranteed
  lease cleanup for image and video jobs.
- Create `tests/test_video_worker.py`: worker lifecycle and cancellation tests.
- Create `safety/video_provenance.py`: visible watermark plus fail-closed C2PA
  sign/verify and event recording.
- Create `tests/test_video_provenance.py`: command, containment, and failure
  behavior.
- Create `orchestrator/video_files.py`: verified-final lookup and containment.
- Modify `services/job-worker/Dockerfile`: pinned worker dependencies, FFmpeg,
  pinned c2patool, and repository safety package.
- Modify `compose/jobs.yml`: worker mounts and provenance configuration.
- Modify `compose/runtime.yml`: read-only verified-final mount and internal
  generation network membership for the orchestrator.
- Modify `compose/gpu.yml`: non-served raw staging volume, internal generation
  network, and optional localhost-only interactive ComfyUI proxy.
- Modify `orchestrator/gpu_controller.py`: generation-aware idle stop timer.
- Modify `tests/test_gpu_controller.py`: deterministic timer tests.
- Create `services/comfyui/video-models.json`: pinned model manifest.
- Create `scripts/provision-video-models`: explicit resumable verified model
  provisioning.
- Create `scripts/init-c2pa`: explicit local signing identity initialization.
- Create `tests/test_video_provisioning.py`: manifest and filesystem safety.
- Modify `services/comfyui/Dockerfile`: pin Blackwell-compatible PyTorch cu128.
- Modify `ai-stack`: `video`, `video-models`, and `video-signing-init` commands.
- Modify `tests/test_ai_stack.sh`: exact selective-start assertions.
- Modify `tests/test_compose_contract.py`: mounts, profiles, and localhost-only
  contracts.
- Modify `.env.example`: non-secret video runtime defaults.
- Modify `comfyui/workflows/README.md`, `README.md`,
  `docs/GETTING_STARTED.md`, and `docs/runbook.md`: exact operation and
  troubleshooting.

---

### Task 1: Video request normalization and cancellation contract

**Files:**

- Create: `orchestrator/video_requests.py`
- Modify: `orchestrator/jobs/models.py`
- Modify: `orchestrator/jobs/bus.py`
- Modify: `orchestrator/main.py`
- Create: `tests/test_video_requests.py`

**Interfaces:**

- Accepted video parameters: `prompt`, `preset`, and `seed`.
- Presets: `fast` and `quality`; omitted preset becomes `fast`.
- Seed: omitted becomes a generated unsigned 32-bit integer; supplied values
  must be integers in `0..4294967295`.
- Cancellation endpoint: `POST /v1/jobs/{job_id}/cancel`.
- New states: `cancel_requested` and `cancelled`.

- [x] **Step 1: Write failing request normalization tests**

In `tests/test_video_requests.py`, directly test a pure
`normalize_video_params(params)` function. Cover:

1. a prompt plus no preset returns `preset == "fast"` and a bounded seed;
2. `quality` is accepted without changing the prompt;
3. blank prompt, unknown preset, Boolean seed, negative seed, oversized seed,
   unknown parameter, and caller-supplied workflow each fail with a stable
   `ValueError` message;
4. repeated normalization preserves a supplied seed;
5. image parameters are unaffected by this helper.

Run:

    pytest -q tests/test_video_requests.py

Expected: FAIL because `orchestrator.video_requests` does not exist.

- [x] **Step 2: Implement the pure validator**

Create `orchestrator/video_requests.py` with constants
`VIDEO_PRESETS = frozenset({"fast", "quality"})` and
`MAX_SEED = 2**32 - 1`. Implement:

    def normalize_video_params(
        params: Mapping[str, object],
    ) -> dict[str, object]:

Return a new dict containing exactly `prompt`, `preset`, and `seed`. Use
`secrets.randbelow(MAX_SEED + 1)` when seed is omitted. Never accept a workflow
filename from the caller.

- [x] **Step 3: Write failing API and state-transition tests**

Use a fake in-memory bus and FastAPI dependency/monkeypatch boundaries to prove:

- `/v1/generate` and `/v1/jobs` store the same normalized video params;
- an unknown preset returns HTTP 400 before publishing;
- cancelling `queued` produces `cancelled` immediately;
- cancelling `running` produces `cancel_requested`;
- cancelling `done`, `error`, or `cancelled` is idempotent and does not erase
  result/error data;
- a missing ID returns 404;
- a concurrent KV revision conflict retries rather than overwriting a newer
  terminal state.

Run:

    pytest -q tests/test_video_requests.py

Expected: FAIL on missing states, endpoint, and bus transition.

- [x] **Step 4: Implement revision-safe cancellation**

Add `CANCEL_REQUESTED` and `CANCELLED` to `JobStatus`. In `JobBus`, implement
`cancel(job_id)` by reading the KV entry with its revision and using
`kv.update(key, value, last=entry.revision)`. Retry revision conflicts a maximum
of three times. The transition table is:

| Current | New |
|---|---|
| queued | cancelled |
| running | cancel_requested |
| cancel_requested | cancel_requested |
| cancelled | cancelled |
| done | done |
| error | error |

Add optional `preset` to `GenerateRequest`. Normalize both video entry points
before constructing a `Job`. Add the cancel endpoint and return the complete
updated job status without exposing any secret or internal signing path.

- [x] **Step 5: Verify Task 1**

Run:

    pytest -q tests/test_video_requests.py
    python3 -m py_compile orchestrator/video_requests.py \
      orchestrator/jobs/models.py orchestrator/jobs/bus.py orchestrator/main.py
    git diff --check

Expected: PASS. Show only the Task 1 diff for review.

---

### Task 2: Fixed preset registry and native ComfyUI API graphs

**Files:**

- Create: `comfyui/workflows/wan21_t2v_fast_api.json`
- Create: `comfyui/workflows/wan22_t2v_quality_api.json`
- Create: `services/job-worker/video_presets.py`
- Create: `tests/test_video_presets.py`

**Preset contract:**

| Preset | Model | Size | Frames | FPS | Duration | Steps | CFG |
|---|---|---:|---:|---:|---:|---:|---:|
| fast | Wan 2.1 T2V 1.3B FP16 | 832x480 | 81 | 16 | 5.0625s | 30 | 6 |
| quality | Wan 2.2 TI2V 5B FP16 | 1280x704 | 81 | 24 | 3.375s | 20 | 5 |

- [x] **Step 1: Write failing registry and workflow tests**

Load the real JSON files through the registry and assert:

- the registry has exactly `fast` and `quality`;
- each entry declares workflow, model, width, height, frames, fps, steps, cfg,
  positive node, seed node, and timeout;
- every referenced node exists and has the expected ComfyUI class type;
- the fast graph uses `EmptyHunyuanLatentVideo`, shared UMT5, Wan 2.1 VAE,
  `CreateVideo` at 16 fps, and `SaveVideo`;
- the quality graph uses `Wan22ImageToVideoLatent` with its optional image input
  absent, shared UMT5, Wan 2.2 VAE, `CreateVideo` at 24 fps, and `SaveVideo`;
- graph construction deep-copies the source, substitutes only prompt, seed, and
  job-scoped output prefix, and leaves a second build pristine;
- output prefixes cannot contain `/`, `..`, a drive prefix, or an absolute path.

Run:

    pytest -q tests/test_video_presets.py

Expected: FAIL because registry and graphs do not exist.

- [x] **Step 2: Create minimal API-format graphs**

Translate the installed official ComfyUI UI templates into API prompt format.
Keep only execution nodes and links; omit notes, previews, and `LoadImage`.
Pin these exact model filenames:

- shared encoder: `umt5_xxl_fp8_e4m3fn_scaled.safetensors`;
- fast diffusion: `wan2.1_t2v_1.3B_fp16.safetensors`;
- fast VAE: `wan_2.1_vae.safetensors`;
- quality diffusion: `wan2.2_ti2v_5B_fp16.safetensors`;
- quality VAE: `wan2.2_vae.safetensors`.

Set `control_after_generate` to `fixed`. Use an output prefix of
`video/aios_video`; the builder replaces only the final basename with
`aios_video_<job_id>` after validating the UUID-like job identifier.

- [x] **Step 3: Implement the immutable registry**

Use a frozen dataclass `VideoPreset` and a literal `PRESETS` mapping. Implement:

    def get_preset(name: str) -> VideoPreset:
    def build_workflow(name: str, prompt: str, seed: int, job_id: str) -> dict:

Load only registry-owned paths resolved beneath `WORKFLOWS_DIR`; never join a
caller-provided workflow name. Validate the workflow shape before mutation.

- [x] **Step 4: Verify Task 2**

Run:

    pytest -q tests/test_video_presets.py
    python3 -m py_compile services/job-worker/video_presets.py
    git diff --check

Expected: PASS. Show only the Task 2 diff for review.

---

### Task 3: Video execution, bounded heartbeat, and worker cleanup

**Files:**

- Create: `services/job-worker/video.py`
- Modify: `services/job-worker/worker.py`
- Create: `tests/test_video_worker.py`

- [x] **Step 1: Write failing executor tests with fake ComfyUI/KV boundaries**

Cover these observable behaviors without a GPU or network:

1. the executor submits the selected fixed graph and records `prompt_id`;
2. history polling accepts an MP4 under `videos`, and tolerates the compatible
   ComfyUI `gifs`/`images` keys only when the file extension is `.mp4`;
3. no output, multiple MP4 outputs, output traversal, wrong output type,
   ComfyUI node errors, and timeout all fail;
4. `cancel_requested` calls `/interrupt`, ends as `cancelled`, and does not run
   provenance;
5. a job cancelled while queued is skipped before GPU acquisition;
6. heartbeat stops immediately when execution ends instead of sleeping out its
   lease duration;
7. lease release runs exactly once after success, execution error,
   cancellation, provenance error, and unexpected exception;
8. a failed lease release is logged and the job remains terminal;
9. result fields exactly match the approved spec and contain no container-only
   signing key path.

Run:

    pytest -q tests/test_video_worker.py

Expected: FAIL because the video executor is absent and the current heartbeat
waits for its full fixed duration.

- [x] **Step 2: Implement the ComfyUI video executor**

Create small functions in `video.py` for:

- prompt submission;
- status/cancellation polling;
- history extraction;
- output path containment under `COMFY_OUTPUT_DIR`;
- post-processing delegation;
- public `/view` URL construction with `urllib.parse.urlencode`.

Use monotonic deadlines. Defaults: fast timeout 1800 seconds, quality timeout
3600 seconds, poll interval 2 seconds. Check cancellation before submission and
on every poll. Because the worker processes one job serially, `/interrupt` is
allowed to stop the current prompt; retain the `prompt_id` only for internal
interrupt handling and sanitized operational logs, never in the public result.

- [x] **Step 3: Refactor the worker lifecycle around `try/finally`**

Replace duration-based heartbeat with a task governed by an `asyncio.Event`.
The job lifecycle must be:

    load latest job
    if cancelled: return without lease
    mark running with a revision-safe update
    acquire IMAGEGEN lease
    start heartbeat task
    execute image or video
    stop and await heartbeat task in finally
    release lease in finally
    write terminal job status
    acknowledge NATS only after terminal status is durable

Do not change the image workflow contract beyond fixing heartbeat termination
and guaranteed release. A cancellation race immediately before final status
must prefer `cancelled` over `done`.

- [x] **Step 4: Verify Task 3**

Run:

    pytest -q tests/test_video_worker.py
    pytest -q tests/test_video_requests.py tests/test_video_presets.py
    python3 -m py_compile services/job-worker/worker.py \
      services/job-worker/video.py
    git diff --check

Expected: PASS.

#### Milestone 1 review

Show the Task 1-3 diff and the above test output. Wait for the user to read the
changed files. Remind the user to commit after approval.

Suggested commit message:

    feat(video): add cancellable Wan generation jobs

Do not stage or commit on the user's behalf.

---

### Task 4: Fail-closed watermark and C2PA provenance

**Files:**

- Create: `safety/video_provenance.py`
- Create: `orchestrator/video_files.py`
- Create: `tests/test_video_provenance.py`
- Modify: `services/job-worker/Dockerfile`
- Modify: `compose/jobs.yml`
- Modify: `compose/runtime.yml`
- Modify: `compose/gpu.yml`
- Modify: `orchestrator/main.py`
- Modify: `services/job-worker/video.py`
- Modify: `tests/test_compose_contract.py`

- [x] **Step 1: Write failing provenance tests**

Use fake command runners and temporary directories. Assert:

- raw input resolves beneath a non-served staging root and the final output
  resolves beneath a separate verified-final root;
- FFmpeg overlays the exact visible text `AI-generated | ai-os` and writes a
  new H.264 MP4 rather than replacing the source in place;
- c2patool signs with the configured manifest and key/certificate paths;
- verification runs against the signed output and must succeed;
- FFmpeg, signing, verification, malformed report, or provenance event-write
  failure raises a typed fatal exception;
- the returned record includes `embedded: true` and `verified: true` but never
  key material or secret paths;
- no partial output is reported as successful.
- a verified final is written as `.partial.mp4`, verified, and atomically
  renamed to `aios_video_<job-id>.mp4`;
- the orchestrator refuses raw, partial, missing, noncanonical, non-video-job,
  non-`done`, or unverified files and serves only the canonical verified final.
- a successful video result contains the orchestrator loopback download URL
  and never contains a ComfyUI `/view` URL or raw-staging path.

Run:

    pytest -q tests/test_video_provenance.py

Expected: FAIL because the module does not exist.

- [x] **Step 2: Implement strict post-processing**

Create `watermark_sign_verify` in `safety/video_provenance.py`. Run
subprocesses with argument arrays, `check=False`, captured text, explicit
timeouts, and no shell. Write temporary derivatives beside the source using
job-specific names. Do not log command arguments containing secret paths.

Record the successful generation through the existing memory provenance event
format, but use a strict write path for video: an event write failure is fatal.
Return only after the signed partial MP4 exists, is non-empty, verification
confirms the manifest, and an atomic rename publishes the canonical final.

Create `orchestrator/video_files.py` as the only final-file resolver. Add
`GET /v1/jobs/{job_id}/video` to `orchestrator/main.py`; it reads the current job
record, requires `type=video`, `status=done`, the exact canonical filename, and
strict verified provenance and SHA-256, then returns a descriptor-pinned
`StreamingResponse`. Derive
the path from a UUID-validated job ID and `VERIFIED_VIDEO_DIR`; never accept a
path from the request or trust `host_paths` as a filesystem input.

- [x] **Step 3: Package the worker reproducibly**

Change the worker build context to the repository root and keep the Dockerfile
at `services/job-worker/Dockerfile`, allowing it to copy only the worker modules
and `safety/`. Add a pinned Python requirements file if needed rather than
installing floating packages inline.

Install FFmpeg in the image. Install c2patool from release tag
`c2patool-v0.27.3` using the Linux x86_64 archive and verify SHA-256:

    830a6a69e96c092b77ddcd2c6f37c3598300a6bce026ae224fdccff1ea9dd393

The image build must not create a signing identity or download video models.

- [x] **Step 4: Add narrow mounts and Compose contract tests**

Create a persistent named volume `video_raw_staging` over ComfyUI's
`/comfyui/ComfyUI/output/video` directory. Mount:

- `./comfyui/workflows:/workflows:ro`;
- `video_raw_staging:/raw-video:ro` in the worker;
- `./data/video/verified:/verified-video` read-write in the
  worker and read-only in the orchestrator;
- `./data/memory:/memory` read-write;
- `./secrets/c2pa:/run/secrets/c2pa:ro`.

Add an internal `generation-network`. ComfyUI joins only that network and has no
host port. The worker joins `generation-network` plus `ai-network`; the
orchestrator joins both. Add a profile-gated CPU-only `comfyui-local-access`
proxy that publishes `127.0.0.1:8188` and joins only `generation-network`.
`./ai-stack comfy` may start it for explicit interactive access; video mode
must not.

Configure variable names and non-secret paths only. Add Compose tests proving
the worker has no Docker socket, no model-tree write mount, no host-wide mount,
and no published port; ComfyUI has no published port and is absent from
`ai-network`; raw staging is not mounted in the orchestrator; verified finals
have the correct write/read mount modes; and the local access proxy is
profile-gated.

- [x] **Step 5: Verify Task 4**

Run:

    pytest -q tests/test_video_provenance.py tests/test_compose_contract.py
    ./ai-stack config
    docker compose --env-file .env \
      -f compose/base.yml -f compose/runtime.yml -f compose/memory.yml \
      -f compose/jobs.yml -f compose/voice.yml -f compose/gpu.yml \
      --profile jobs config -q
    git diff --check

Expected: PASS. Do not build the image yet.

---

### Task 5: Generation-safe idle GPU shutdown

**Files:**

- Modify: `orchestrator/gpu_controller.py`
- Modify: `tests/test_gpu_controller.py`
- Modify: `compose/runtime.yml`
- Modify: `.env.example`

- [x] **Step 1: Write deterministic failing timer tests**

Inject clock/timer factories or expose a small scheduler boundary. Prove:

- releasing the final `IMAGEGEN` lease schedules one stop after 120 seconds;
- a new `IMAGEGEN` acquisition invalidates the old timer;
- a stale timer cannot stop ComfyUI after a newer generation begins;
- multiple generation leases delay scheduling until the last release;
- expired lease reclamation follows the same rule;
- HERMES, CODER, and VISION release never schedules an automatic stop;
- the timer stops only `ai-comfyui`, sets `active` to `None` only if it is still
  `IMAGEGEN`, and never starts/restores another workload;
- `GPU_GEN_IDLE_STOP_SEC=0` disables the timer for troubleshooting.

Run:

    pytest -q tests/test_gpu_controller.py

Expected: FAIL because release currently only removes the lease.

- [x] **Step 2: Implement a generation token and daemon timer**

Under the existing controller lock, maintain an integer generation token. Every
new `IMAGEGEN` lease increments it and cancels/invalidates the prior timer.
After the final generation lease disappears, capture the token and start a
daemon timer. Its callback reacquires the lock and stops ComfyUI only when:

- the token is unchanged;
- no `IMAGEGEN` lease exists;
- `active == "IMAGEGEN"`;
- ComfyUI is still the selected target.

Use `GPU_GEN_IDLE_STOP_SEC`, default `120`. Apply this shared release helper to
explicit release and expiry reclamation.

- [x] **Step 3: Wire the non-secret default and verify**

Add `GPU_GEN_IDLE_STOP_SEC=${GPU_GEN_IDLE_STOP_SEC:-120}` to the orchestrator
environment and document it in `.env.example`.

Run:

    pytest -q tests/test_gpu_controller.py
    ./ai-stack config
    git diff --check

Expected: PASS.

#### Milestone 2 review

Show the Task 4-5 diff and test output. Wait for the user to read the changed
files. Remind the user to commit after approval.

Suggested commit message:

    feat(video): enforce provenance and idle GPU shutdown

Do not stage or commit on the user's behalf.

---

### Task 6: Explicit verified model and signing-identity provisioning

**Files:**

- Create: `services/comfyui/video-models.json`
- Create: `scripts/provision-video-models`
- Create: `scripts/init-c2pa`
- Create: `tests/test_video_provisioning.py`

- [x] **Step 1: Write failing manifest and provisioner tests**

Run the scripts against temporary roots and local fixture URLs. Assert:

- the manifest contains exactly the five approved artifacts and exact pinned
  revisions, sizes, and SHA-256 values from the design spec;
- `fast` selects shared encoder plus Wan 2.1 diffusion/VAE;
- `quality` selects shared encoder plus Wan 2.2 diffusion/VAE;
- `all` is their de-duplicated union;
- an existing valid file is skipped;
- downloads use a `.part` file, support HTTP resume, verify byte length and
  checksum, then atomically rename;
- an existing invalid final file is never overwritten or deleted;
- traversal and symlink escape from the model root fail;
- the signing initializer refuses non-empty unexpected content, creates only
  P-256 ES256 identity/manifest files under its configured temporary test root,
  and applies directory `0700` and private-file `0600` modes;
- re-running identity initialization is idempotent and never prints the private
  key.

Run:

    pytest -q tests/test_video_provisioning.py

Expected: FAIL because manifest and scripts do not exist.

- [x] **Step 2: Create the exact pinned manifest**

Copy the approved repository IDs, immutable revisions, source paths, byte
lengths, and SHA-256 values from the design spec without changing them. Include
license and upstream model-card URLs as metadata. Do not include tokens or a
floating `main` revision.

- [x] **Step 3: Implement safe explicit provisioners**

`scripts/provision-video-models` accepts `fast`, `quality`, or `all`, defaults
the root to `data/comfyui/ComfyUI/models`, creates only required model
subdirectories, and prints filenames/progress/checksum results without reading
or displaying secrets.

`scripts/init-c2pa` defaults to `secrets/c2pa`, checks that `openssl` exists,
creates a local self-signed P-256 certificate and ES256 manifest configuration,
and never prints private material. It must not contact a CA or use the user's
domain. Public validators may report the local identity as untrusted; local
verification must be cryptographically valid.

- [x] **Step 4: Verify Task 6 without touching runtime data or secrets**

Run only temporary-root tests:

    pytest -q tests/test_video_provisioning.py
    bash -n scripts/provision-video-models scripts/init-c2pa
    git diff --check

Expected: PASS. Do not invoke either script against its default root yet.

---

### Task 7: Blackwell runtime pinning and selective launcher commands

**Files:**

- Modify: `services/comfyui/Dockerfile`
- Modify: `ai-stack`
- Modify: `tests/test_ai_stack.sh`
- Modify: `tests/test_compose_contract.py`

- [x] **Step 1: Write failing launcher selection tests**

Extend the fake-command launcher test to prove:

- `./ai-stack video` stops competing GPU services, starts only `comfyui` in
  profile `gen`, then starts only `ai-job-worker` with `--no-deps`;
- `./ai-stack video` never starts `comfyui-local-access`;
- `./ai-stack comfy` starts ComfyUI plus the localhost-only access proxy;
- it does not start Hermes, coder, vision, voice, detect, media, or core;
- readiness failure prevents the worker start;
- `video-models fast|quality|all` delegates to the provisioner and never invokes
  Docker Compose;
- `video-signing-init` delegates to the initializer and never invokes Compose;
- invalid provisioning arguments exit 2 without writing anything;
- `gpu-stop` continues to stop ComfyUI and never uses `down`, `rm`, prune, or a
  volume flag.

Run:

    bash tests/test_ai_stack.sh

Expected: FAIL because the commands do not exist.

- [x] **Step 2: Pin the ComfyUI PyTorch runtime**

Pin:

- `torch==2.7.0` from the cu128 index;
- `torchvision==0.22.0` from the cu128 index;
- `torchaudio==2.7.0` from the cu128 index.

Do not add xformers, flash-attention, SageAttention, or another fused extension
until an explicit sm_120 compatibility test passes. Preserve the existing CUDA
12.8 base and current ComfyUI source layout.

- [x] **Step 3: Add the launcher commands**

Implement `video` as a specialized generation command:

1. use the existing GPU competitor stop logic;
2. start `comfyui` with `--profile gen up -d --no-deps comfyui`;
3. wait for ComfyUI readiness from inside the internal generation network,
   without publishing its port;
4. start `ai-job-worker` with `--profile gen up -d --no-deps ai-job-worker`.

Keep `comfy` as the explicit interactive command: start ComfyUI plus
`comfyui-local-access`, then wait on `http://127.0.0.1:8188/`. Add help text
explaining that interactive access exposes raw ComfyUI outputs locally and is
not started by video jobs, while `video-models` downloads roughly 21.24 GB for
`all` and uses no GPU.

- [x] **Step 4: Verify Task 7**

Run:

    bash tests/test_ai_stack.sh
    pytest -q tests/test_compose_contract.py
    ./ai-stack config
    docker compose --env-file .env \
      -f compose/base.yml -f compose/runtime.yml -f compose/memory.yml \
      -f compose/jobs.yml -f compose/voice.yml -f compose/gpu.yml \
      --profile gen config -q
    git diff --check

Expected: PASS. Do not build or start ComfyUI yet.

---

### Task 8: Operator documentation and full non-runtime verification

**Files:**

- Modify: `comfyui/workflows/README.md`
- Modify: `README.md`
- Modify: `docs/GETTING_STARTED.md`
- Modify: `docs/runbook.md`

- [x] **Step 1: Document the exact safe workflow**

Document in this order:

    ./ai-stack config
    ./ai-stack core
    ./ai-stack video-signing-init
    ./ai-stack video-models fast
    ./ai-stack video

Provide `curl` examples for fast and quality submission, status polling, and
cancellation without API keys or private values. Document:

- fast and quality dimensions/duration/model footprint;
- model download locations and checksum behavior;
- local-only ComfyUI access;
- the 120-second idle stop;
- `./ai-stack gpu-status` and `./ai-stack gpu-stop`;
- no automatic previous-workload restoration;
- self-signed C2PA trust expectations;
- fail-closed watermark/sign/verify behavior;
- missing model, checksum mismatch, signing identity, ComfyUI node error,
  cancellation, timeout, VRAM, and output-path troubleshooting;
- rollback stops services but never deletes data:

      ./ai-stack gpu-stop
      ./ai-stack compose stop ai-job-worker

- [x] **Step 2: Run the complete non-destructive suite**

Run:

    bash tests/test_ai_stack.sh
    bash -n ai-stack scripts/ai-stack scripts/provision-video-models \
      scripts/init-c2pa
    pytest -q \
      tests/test_compose_contract.py \
      tests/test_gpu_controller.py \
      tests/test_model_routing.py \
      tests/test_orchestrator_startup.py \
      tests/test_generate_intent.py \
      tests/test_video_requests.py \
      tests/test_video_presets.py \
      tests/test_video_worker.py \
      tests/test_video_provenance.py \
      tests/test_video_provisioning.py
    python3 -m py_compile \
      orchestrator/main.py \
      orchestrator/gpu_controller.py \
      orchestrator/video_requests.py \
      orchestrator/jobs/models.py \
      orchestrator/jobs/bus.py \
      services/job-worker/worker.py \
      services/job-worker/video.py \
      services/job-worker/video_presets.py \
      safety/video_provenance.py
    ./ai-stack config
    git diff --check
    git status --short

Expected: all tests and validations pass. Warnings already present in the
baseline may remain, but no new warning is accepted without review.

#### Milestone 3 review

Show the Task 6-8 diff, exact verification output, and the complete working-tree
status. Wait for the user to read the files. Remind the user to commit after
approval.

Suggested commit message:

    feat(ops): provision and operate local video generation

Do not stage or commit on the user's behalf.

---

### Task 9: Explicitly approved runtime checkpoints

This task changes local runtime state and therefore does not begin merely
because Tasks 1-8 pass. Present the full diff and obtain a fresh user approval.

- [ ] **Checkpoint A: Build and identity initialization**

After approval:

    ./ai-stack video-signing-init
    ./ai-stack compose --profile gen build ai-job-worker comfyui

Validate file presence and permissions by filename/mode only. Never display the
private key or certificate body. Run the worker/provenance unit tests again.

- [ ] **Checkpoint B: Fast model provisioning and smoke test**

After approval:

    ./ai-stack video-models fast
    ./ai-stack video
    ./ai-stack gpu-status

Verify ComfyUI `/object_info` contains `UNETLoader`, `CLIPLoader`, `VAELoader`,
`EmptyHunyuanLatentVideo`, `ModelSamplingSD3`, `KSampler`, `VAEDecode`,
`CreateVideo`, and `SaveVideo`. Submit one short fast job, poll to terminal,
verify the output is visibly watermarked and C2PA verification passes, then
wait more than 120 seconds and prove ComfyUI stops while CPU services remain
running.

Stop and report before downloading quality models.

- [ ] **Checkpoint C: Quality model provisioning and smoke test**

Only after another explicit approval:

    ./ai-stack video-models quality
    ./ai-stack video

Verify `Wan22ImageToVideoLatent` exists, then submit one quality job. Confirm
dimensions, frames, fps, provenance, result metadata, lease release, and idle
shutdown. Do not compare subjective quality until both files have passed the
same provenance and media-integrity checks.

- [ ] **Checkpoint D: Final runtime report**

Report:

- exact commands executed;
- model filenames, expected/actual byte counts, and checksum pass/fail without
  exposing unrelated directory contents;
- service and GPU status;
- API job results and elapsed time;
- provenance verification status;
- idle-shutdown result;
- any failure and safe rollback command;
- complete final diff and `git status --short`.

If runtime-only corrections change tracked files, create a fourth review
milestone and suggest an appropriate conventional commit message based on the
actual fix. Do not stage or commit it.
