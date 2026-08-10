# Content Pipeline Stabilization Design

> **Implementation note (2026-08-09):** Commit `7566f59` bundled this approved
> design with pre-existing side-work fixes. The stabilization plan validates
> those fixes forward instead of rewriting that commit.

## Context

The repository already contains two implemented media layers:

- on-demand, provenance-verified text-to-video generation through the existing
  orchestrator job queue and exclusive GPU controller; and
- a first-slice host CLI that turns a manually supplied topic and sources into
  a locally assembled video.

A real pipeline run exposed a narrow set of operational gaps. The current
working tree contains fixes for agent model selection, agent GPU-lane
acquisition, Hermes cold-start timing, long-running script/storyboard requests,
storyboard output length, image-job diagnostics, and image result paths. The
automated suite passes with those changes, but the fixes are not yet a reviewed
milestone and the new agent-routing behavior lacks direct regression coverage.

The side work also added automatic NAS archival. That path can transfer
generated images, narration audio, and other work artifacts before every media
type has verified export provenance, and it deletes the local work directory
after a successful copy. Both behaviors conflict with this repository's
local-first and data-preservation requirements.

## Goal

Create a safe, reviewable stabilization milestone and then prove the existing
topic-to-video first slice with a short, local-only runtime checkpoint.

Success means a manually supplied topic and sources can produce a playable
2-3-scene MP4 with narration and burned-in subtitles while preserving resumable
state, keeping all artifacts local, and never running more than one heavy GPU
service at a time.

## Scope

### Retained runtime fixes

- Use `local-hermes` for the three script agents and storyboard agent.
- Route agent execution through the same model-to-GPU-lane selection used by
  chat completion requests.
- Acquire the selected lane before invoking a pydantic-ai agent so Hermes is
  started on demand and competing heavy services are evicted.
- Increase the default Hermes readiness timeout from 120 seconds to 300
  seconds, matching observed Blackwell cold-start behavior.
- Increase the host script and storyboard HTTP timeouts to 600 seconds.
- Give the storyboard agent a 4096-token response budget without increasing
  the shared default for unrelated callers.
- Preserve bounded ComfyUI validation/submission details in failed image jobs.
- Return image `host_paths` using the same configured output root as the
  synchronous image path, so ffmpeg assembly can locate generated files.
- Add an optional `--max-scenes N` smoke-run limit. It truncates a newly
  generated storyboard before scenes are persisted, is rejected when resuming
  a run that already has scenes, and does not change the default full-run
  behavior.

### Safety correction

- Remove automatic NAS transfer and local work-directory deletion from the
  normal pipeline execution path.
- Remove the NAS-specific CLI integration, configuration variables, tests, and
  operator documentation introduced for that automatic behavior.
- Keep unrelated database, resume, and assembly corrections from the same side
  work.
- Keep every proof-run artifact under `data/content/`.
- Defer all export, NAS, publishing, and upload behavior until a separate design
  establishes final-media watermarking, C2PA signing, verification, manifest
  contents, retention, and an explicit operator-controlled export command.

### Explicitly out of scope

- Automated topic discovery.
- n8n workflow authoring.
- YouTube or other publishing.
- Background music.
- Analytics and feedback loops.
- Multi-channel profiles.
- Voice cloning.
- Quality-model provisioning or subjective quality comparisons.
- Deleting prior runtime data, generated media, models, caches, volumes, or
  credentials.

## Architecture

The existing host-driven pipeline remains intact:

```text
topic + 1-3 sources
        |
        v
Hermes outline -> expand -> polish -> storyboard
        |
        v
existing /v1/generate queue -> sequential ComfyUI image/video jobs
        |
        v
Kokoro narration -> Whisper timestamps -> ffmpeg assembly
        |
        v
data/content/output/<run-id>.mp4
```

The driver continues to communicate with the orchestrator, TTS, and STT only
through loopback HTTP APIs. It does not import service internals or add a new
GPU-facing path.

Hermes is the heavy service during script and storyboard generation. Media
jobs then acquire the existing `IMAGEGEN` lease, which switches the exclusive
GPU lane to ComfyUI and stops Hermes. Image and video scenes are processed
sequentially. Kokoro, Whisper, n8n, the orchestrator, and the job worker remain
CPU services.

No archive or export step follows assembly. Completion ends after the local
MP4 and state records are written.

## Failure handling and preservation

- Agent startup or inference failures surface through the existing HTTP error
  contract and leave the run resumable.
- A failed scene job, narration call, transcription, or assembly stops the run
  and records an error instead of skipping the scene.
- Assembly continues to render to a temporary path and atomically promote the
  finished MP4 only after every ffmpeg step succeeds.
- No partial output is recorded in `final_output`.
- Runtime failures do not trigger cleanup, archive, upload, or deletion.
- ComfyUI error details are bounded before returning to callers.
- No secret values are logged, copied into documentation, or added to tracked
  files.

## Automated verification

Add or strengthen regression tests for:

- agent model name to GPU-lane selection;
- `gpu.acquire()` around GPU-backed agent execution and CPU behavior for
  CPU-backed agents;
- Hermes readiness timeout behavior;
- per-agent storyboard response-budget configuration;
- script and storyboard caller timeouts;
- image workflow validation/submission errors;
- image `host_paths`, including subfolders and configured output roots;
- smoke-run scene limiting, invalid values, and resume behavior;
- removal of automatic archive and deletion behavior;
- compatibility of existing image/video job result contracts.

The milestone verification commands are:

```bash
python3 -m pytest -q tests orchestrator/tests
bash tests/test_ai_stack.sh
python3 -m py_compile \
  orchestrator/main.py orchestrator/gpu_controller.py \
  orchestrator/agents/script_outline.py \
  orchestrator/agents/script_expand.py \
  orchestrator/agents/script_polish.py \
  orchestrator/agents/storyboard.py \
  scripts/content_pipeline/script_stages.py \
  scripts/content_pipeline/storyboard.py \
  services/job-worker/worker.py
./ai-stack config
git diff --check
```

No automated test may contact an external network, start a real GPU workload,
or write to the real `data/content/` tree.

## Local runtime checkpoint

The runtime checkpoint is a separate approval gate after the tracked diff is
reviewed and committed. It requires explicit operator permission to write to
`data/content/` and start the managed GPU workloads.

The checkpoint will:

1. confirm the required CPU services are healthy;
2. confirm no heavy GPU workload is active;
3. run one manually selected topic with pasted local source text and
   `--max-scenes 3`;
4. verify each scene transitions through the persisted state machine;
5. verify only Hermes or ComfyUI occupies the heavy GPU lane at any moment;
6. verify the resulting MP4 with ffprobe and a local playback-oriented media
   integrity check;
7. record elapsed time, output duration, scene count, and final path without
   exposing source contents or secrets; and
8. stop managed heavy GPU workloads with `./ai-stack gpu-stop`.

`NAS_HOST` and all other export targets remain unused during this checkpoint.
No model provisioning, secret initialization, credential change, data
deletion, or public routing change is part of the run.

## Rollback

The work is split into separate reviewable commits: first the safety correction
that keeps artifacts local, then the runtime fixes and their tests, then plan
and operator documentation. Runtime-fix rollback must not revert the earlier
safety commit or restore automatic transfer/deletion. Operational rollback is:

```bash
./ai-stack gpu-stop
```

Rollback never removes `data/content/`, generated files, model files, caches,
containers, volumes, or credentials. Any later cleanup requires a separate,
explicit request naming the exact target.

## Follow-up sequence

After the short local proof succeeds, future work resumes as separate design
and implementation milestones:

1. provenance-complete export and retention;
2. automated topic discovery;
3. n8n orchestration;
4. publishing with explicit credentials and consent gates; and
5. analytics and feedback-driven topic selection.
