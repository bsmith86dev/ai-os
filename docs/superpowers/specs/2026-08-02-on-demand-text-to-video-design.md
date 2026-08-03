# On-Demand Text-to-Video Design

**Date:** 2026-08-02

**Status:** Approved in conversation; awaiting written-spec review

## Goal

Add local text-to-video generation with `fast` and `quality` presets to the
existing async job pipeline. Video generation must use the existing on-demand
ComfyUI GPU lane, preserve the single-heavy-workload invariant, and publish no
result until watermarking and C2PA provenance have succeeded.

## Scope

The first release supports text-to-video only:

- `fast`: approximately five seconds at 832x480 and 16 FPS;
- `quality`: approximately 3.4 seconds at 1280x704 and 24 FPS;
- explicit, pinned model provisioning;
- asynchronous generation through NATS and the job worker;
- cancellation, bounded timeouts, GPU lease cleanup, and idle shutdown;
- visible watermarking, embedded C2PA provenance, and local event logging.

Image-to-video, audio generation, prompt extension through an LLM, public
hosting, remote signing, and arbitrary caller-supplied workflows are out of
scope.

## Selected Approach

Use native Wan workflows in the existing ComfyUI service.

### Fast preset

- Model: Wan 2.1 T2V 1.3B FP16
- License: Apache-2.0
- Output: 832x480, 81 frames, 16 FPS, 5.0625 seconds
- Maximum execution deadline: 20 minutes

Wan documents approximately 8.19 GB of VRAM for the 1.3B model. This is the
low-latency iteration preset, though actual RTX 5090 latency must be measured.

### Quality preset

- Model: Wan 2.2 TI2V 5B FP16
- License: Apache-2.0
- Output: 1280x704, 81 frames, 24 FPS, 3.375 seconds
- Maximum execution deadline: 45 minutes

ComfyUI documents native offloading for this model and says the packaged
workflow can fit in 8 GB of VRAM. The RTX 5090 has sufficient VRAM, but actual
latency and CPU-offload traffic must be benchmarked locally.

### Rejected first-release alternatives

- LTX-2.3 is substantially larger, depends on a community license, and adds a
  custom-node/offload surface that is unnecessary for the first milestone.
- HunyuanVideo 1.5 has a region-limited community license and a larger,
  less-native integration surface.
- Wan 2.2 T2V-A14B is excluded because the official single-GPU path requires
  at least 80 GB of VRAM.

Future models remain pluggable through a workflow, preset registry entry, and
pinned model-manifest entries. They do not require a new GPU lane when they run
through ComfyUI.

## Architecture

```text
POST /v1/generate or POST /v1/jobs
        |
        | video job: prompt, preset, optional seed
        v
NATS JetStream + JOB_STATUS KV
        v
CPU ai-job-worker
        |
        | acquire exclusive IMAGEGEN lease
        v
On-demand ai-comfyui + curated Wan workflow on internal generation network
        v
raw MP4 in non-served video_raw_staging volume
        v
validate -> watermark -> C2PA sign -> C2PA verify -> event log
        v
atomic rename into verified-final bind
        v
loopback orchestrator download endpoint + published job result
        |
        | release lease
        v
120-second idle timer -> stop ai-comfyui if still idle
```

There is no new GPU daemon. `ai-comfyui` remains the only heavy service for
image and video generation. The controller remains the only component allowed
to start or stop GPU containers. In video mode, ComfyUI has no published host
port and joins only a dedicated internal generation network. The interactive
`./ai-stack comfy` command may start a separate localhost-only access proxy;
`./ai-stack video` never starts that proxy.

## Runtime Compatibility

The existing ComfyUI image is already based on CUDA 12.8. Keep that architecture
and pin its PyTorch chain instead of introducing a second image:

- `torch==2.7.0` from the official `cu128` index;
- `torchvision==0.22.0` from the official `cu128` index;
- `torchaudio==2.7.0` from the official `cu128` index.

PyTorch 2.7 is the selected baseline because it is the first release with
official Blackwell binaries and CUDA 12.8 wheels. Do not add FlashAttention,
SageAttention, xFormers, or another fused extension unless its exact build is
verified for `sm_120`.

The bind-mounted ComfyUI source remains preserved. Neither image startup nor
model provisioning updates it. `video-status` and `video` query ComfyUI's
`/object_info` endpoint and require the exact core node types referenced by the
two curated workflows, including `EmptyHunyuanLatentVideo`,
`Wan22ImageToVideoLatent`, and `SaveVideo`. Missing nodes produce an actionable
compatibility error before the launcher reports ready or the worker submits a
workflow. Repository tests validate the workflows against a captured
object-info fixture; the runtime checkpoint validates them against the
installed source.

## Operator Commands

### `./ai-stack video-models fast|quality|all`

Provision pinned public model files without starting a GPU workload.

- The argument is required and accepts only `fast`, `quality`, or `all`.
- Files are written only below `data/comfyui/ComfyUI/models/`.
- The command checks free disk space before downloading.
- Existing files with the expected size and SHA-256 are reused.
- Invalid existing files cause a clear error; they are never overwritten or
  deleted automatically.
- Downloads use a sibling `.partial` file and atomic rename after checksum
  verification.
- No host-level package installation is required.
- Startup never downloads models.

### `./ai-stack video`

Select the generation workload safely:

1. stop competing managed heavy GPU containers;
2. create/start `ai-comfyui` through the canonical Compose project;
3. create/start the CPU-only `ai-job-worker` without starting another heavy
   profile;
4. wait for ComfyUI and the worker to be ready;
5. print localhost-only job submission and status endpoints.

The command must not start Hermes, coder, vision, voice cloning, or any legacy
video container.

### `./ai-stack video-status`

Report only model-file readiness, ComfyUI/job-worker state, active generation
lease information, and GPU status. It must not start or stop anything.

## Model Manifest

The repository owns a non-secret JSON manifest containing repository, immutable
revision, source path, destination relative to
`data/comfyui/ComfyUI/models/`, byte size, SHA-256, and preset membership.

### Shared files

| Destination | Source repository and revision | Bytes | SHA-256 |
|---|---|---:|---|
| `text_encoders/umt5_xxl_fp8_e4m3fn_scaled.safetensors` | `Comfy-Org/Wan_2.1_ComfyUI_repackaged@06e001fc51048fb03433a6fb25334de7836704a5`, `split_files/text_encoders/umt5_xxl_fp8_e4m3fn_scaled.safetensors` | 6735906897 | `c3355d30191f1f066b26d93fba017ae9809dce6c627dda5f6a66eaa651204f68` |

### Fast files

| Destination | Source repository and revision | Bytes | SHA-256 |
|---|---|---:|---|
| `diffusion_models/wan2.1_t2v_1.3B_fp16.safetensors` | `Comfy-Org/Wan_2.1_ComfyUI_repackaged@06e001fc51048fb03433a6fb25334de7836704a5`, `split_files/diffusion_models/wan2.1_t2v_1.3B_fp16.safetensors` | 2838303560 | `be531024cd9018cb5b48c40cfbb6a6191645b1c792eb8bf4f8c1c6e10f924dc5` |
| `vae/wan_2.1_vae.safetensors` | same repository and revision, `split_files/vae/wan_2.1_vae.safetensors` | 253815318 | `2fc39d31359a4b0a64f55876d8ff7fa8d780956ae2cb13463b0223e15148976b` |

### Quality files

| Destination | Source repository and revision | Bytes | SHA-256 |
|---|---|---:|---|
| `diffusion_models/wan2.2_ti2v_5B_fp16.safetensors` | `Comfy-Org/Wan_2.2_ComfyUI_Repackaged@fb1388adc906ab39ffc26ee40e96b22886b56bc4`, `split_files/diffusion_models/wan2.2_ti2v_5B_fp16.safetensors` | 9999658848 | `456f901338bd9eadbded3828b819109a9b68e8a525ca5cf8d0049a69fcfeca1e` |
| `vae/wan2.2_vae.safetensors` | same repository and revision, `split_files/vae/wan2.2_vae.safetensors` | 1409400960 | `e40321bd36b9709991dae2530eb4ac303dd168276980d3e9bc4b6e2b75fed156` |

Provisioning all files requires 21,237,085,583 bytes before temporary download
overhead. The preflight requires enough free space for the largest missing file
plus its `.partial` copy and a 2 GiB safety margin.

## Preset Registry and Workflows

The worker owns a typed preset registry. Callers select only a preset name.
Each registry record fixes:

- workflow filename;
- model identity and model filenames;
- prompt, negative-prompt, seed, width, height, length, and FPS node/field
  locations;
- allowed output suffix (`.mp4`);
- execution deadline;
- expected dimensions, frames, FPS, and duration.

Curated API-format workflows live directly under `comfyui/workflows/`:

- `wan21_t2v_fast.json`
- `wan22_t2v_quality.json`

The workflow loader resolves filenames against `WORKFLOWS_DIR`, rejects path
separators, and accepts only registry entries. The substituted graph is copied
before modification so concurrent jobs cannot share mutable state.

## API Contract

`GenerateRequest` gains optional `preset` and retains optional `seed`.

For `type="video"`:

- `prompt` is required and must contain non-whitespace text;
- `preset` defaults to `fast`;
- `preset` accepts only `fast` or `quality`;
- `seed` is generated when absent and returned in the result;
- caller-supplied workflow, dimensions, frames, FPS, model path, or output path
  are rejected.

The lower-level `POST /v1/jobs` video path validates the same parameter
contract before storing the job.

A successful job result contains:

```json
{
  "preset": "fast",
  "workflow": "wan21_t2v_fast.json",
  "model": "wan2.1_t2v_1.3B_fp16.safetensors",
  "seed": 1234,
  "width": 832,
  "height": 480,
  "frames": 81,
  "fps": 16,
  "duration_seconds": 5.0625,
  "files": ["aios_video_<job-id>.mp4"],
  "host_paths": ["data/video/verified/aios_video_<job-id>.mp4"],
  "view_urls": ["http://127.0.0.1:8001/v1/jobs/<job-id>/video"],
  "sha256": "<verified-final-sha256>",
  "provenance": {
    "embedded": true,
    "verified": true,
    "manifest_label": "ai-os.local.video"
  }
}
```

No file or URL appears in a successful result before provenance verification.

## Worker Lifecycle

The worker factors image and video execution into focused modules rather than
growing the current monolithic script further.

For a video job:

1. validate parameters and resolve the preset;
2. acquire the exclusive `IMAGEGEN` lease;
3. load and substitute the curated workflow;
4. submit to ComfyUI and retain the returned prompt ID;
5. run a cancellable heartbeat task while polling;
6. check cancellation state during every poll;
7. validate the returned MP4 record and path containment;
8. watermark into a new staging file;
9. sign the staging file into the final MP4;
10. verify the embedded manifest;
11. append the existing local generation event using the final file hash;
12. publish the final result;
13. cancel/await heartbeat cleanup and release the lease in `finally`.

Heartbeat cleanup must not wait for the original heartbeat duration after a
job completes.

## Cancellation

Add `POST /v1/jobs/{job_id}/cancel`.

- Queued jobs become `cancelled` and are ignored when dequeued.
- Running jobs become `cancel_requested`.
- The worker checks cancellation between ComfyUI polls.
- Because the GPU lease is exclusive, the worker may interrupt the active
  ComfyUI prompt after confirming the prompt ID belongs to that job.
- Final state is `cancelled`; partial files are not published.
- Lease and heartbeat cleanup still occur in `finally`.
- Cancelling a terminal job is idempotent and returns its existing status.

## GPU Idle Shutdown

The controller gains a lease-triggered idle shutdown for `IMAGEGEN` only.

- Default: `GPU_GEN_IDLE_STOP_SEC=120`.
- Releasing the final generation lease schedules a daemon timer.
- A new generation lease cancels or invalidates the pending timer.
- The timer captures a monotonic generation token and rechecks under the
  controller lock that there are no `IMAGEGEN` leases and the active lane is
  still `IMAGEGEN`.
- Only then does the controller stop `ai-comfyui` and clear the active lane.
- It never restores the previously active heavy service.
- Manually started Hermes, coder, or vision services are unaffected by this
  lease-triggered timer.

## Watermark and C2PA Provenance

### Visible watermark

FFmpeg produces a new MP4 with a small, readable `AI-generated | ai-os` mark in
the lower-right safe area. The input MP4 is never modified in place. The final
video uses H.264 video in a monolithic MP4 container for predictable browser
playback and C2PA BMFF support.

### C2PA tooling

The worker image includes the official Linux x86-64 `c2patool` release:

- release: `contentauth/c2pa-rs` tag `c2patool-v0.27.3`;
- asset: `c2patool-v0.27.3-x86_64-unknown-linux-gnu.tar.gz`;
- SHA-256: `830a6a69e96c092b77ddcd2c6f37c3598300a6bce026ae224fdccff1ea9dd393`.

The build verifies the archive hash before installing the binary.
The same image installs FFmpeg for MP4 validation, H.264 watermark encoding,
and duration/dimension inspection; no host-level FFmpeg installation is used.

### Local signing identity

An explicit idempotent initializer creates a P-256 ES256 private key and a
self-signed local X.509 certificate only under `secrets/c2pa/`.

- Existing key or certificate files are never overwritten.
- Private-key mode is `0600`; directory mode is `0700`.
- The key and certificate are mounted read-only into the worker.
- The private key is never printed, logged, copied into an image, or committed.
- The identity name is `ai-os local generator`; no domain, DNS, Cloudflare, or
  public route is required.
- Local verification uses the generated certificate as an explicit allowed
  signer. Public validators may report it as untrusted because it is not rooted
  in the official C2PA trust list.

The manifest declares `trainedAlgorithmicMedia` creation and includes prompt,
preset, model, workflow, seed, dimensions, frame count, FPS, and the ai-os
claim-generator identity. `c2patool` signs to a new output path and then
verifies the embedded manifest. Signing or verification failure is fatal to the
job result.

The existing `safety/provenance.py` records the final SHA-256 and event only
after successful C2PA verification.

## Filesystem and Container Boundaries

The worker receives only the mounts it needs:

- curated workflows: read-only;
- ComfyUI `output/video` staging volume: read-only;
- verified-final video bind: read-write for atomic publication;
- `secrets/c2pa/`: read-only;
- memory event directory: read-write for provenance logging.

ComfyUI, the worker, and the orchestrator communicate on a dedicated internal
generation network. ComfyUI does not join the broad `ai-network` in video mode.
The worker also joins `ai-network` for NATS and orchestrator APIs. Raw staging
is never bind-mounted into the orchestrator and is not reachable through a
host port.

All raw paths must resolve beneath the staging mount, and all final paths must
resolve beneath the verified-final root. Symlinks or traversal escaping either
root are rejected. The worker writes a job-scoped `.partial.mp4`, verifies its
watermark and C2PA manifest, then atomically renames it to the canonical
`aios_video_<job-id>.mp4` filename.

The orchestrator mounts `data/video/verified` read-only, outside ComfyUI's
filesystem tree, and serves only
`GET /v1/jobs/{job_id}/video` on its existing loopback publication. The route
requires a terminal `done` video job, exact canonical filename, and result
provenance with both `embedded` and `verified` true. It derives the filesystem
path from the validated job ID rather than trusting a caller path. Partial,
raw, missing, noncanonical, digest-mismatched, or unverified files are never
served. Media responses stream from a descriptor opened relative to the trusted
directory with `O_NOFOLLOW`; the pathname is never reopened after validation.

No implementation or test writes to `models/`, `hf-cache/`, or any unrelated
data directory. Real model downloads and runtime clips occur only at the
separate operator-approved runtime checkpoint.

## Error Handling

The following conditions produce terminal `error` status without published
files or URLs:

- preset or parameter validation failure;
- required model file missing or checksum mismatch;
- ComfyUI unavailable, rejection, malformed response, or timeout;
- unexpected output suffix, missing file, or path escape;
- FFmpeg validation or watermark failure;
- missing C2PA credentials;
- C2PA signing or verification failure;
- provenance event-write failure.

Cancellation produces terminal `cancelled`, not `error`. GPU lease release and
heartbeat cleanup occur for success, error, cancellation, and worker shutdown.
Errors returned to callers contain operational context but never certificate,
private-key, environment, or secret values.

## Testing Strategy

All implementation follows red-green TDD.

### Pure/unit tests

- preset selection and defaulting;
- rejection of arbitrary workflow/model/path/dimension fields;
- exact workflow node substitution for both presets;
- deterministic seed preservation and generated-seed reporting;
- output extraction and containment;
- model-manifest schema, byte counts, hashes, and preset membership;
- disk-space and existing-file decisions without network access;
- C2PA manifest content with no private-key material.

### Worker tests

- success through fake ComfyUI responses and temporary output files;
- heartbeat stops promptly on every terminal path;
- timeout, malformed output, watermark failure, signing failure, verification
  failure, and event-log failure remain unpublished;
- queued and running cancellation behavior;
- lease release occurs exactly once in every terminal path.

### Controller tests

- final `IMAGEGEN` lease schedules a 120-second idle stop;
- a new generation lease invalidates the old timer;
- a stale timer cannot stop a new lane;
- non-generation lanes are not stopped by the generation timer;
- no previous heavy service is restored.

### Launcher and Compose contracts

- `video-models` never invokes Compose or Docker GPU operations;
- `video` selects only ComfyUI plus the CPU worker;
- `video-status` is read-only;
- worker secret mount is read-only;
- all published ports remain loopback-only;
- no profile selects multiple heavy services.

### Runtime checkpoint

After code, tests, reviews, and a user milestone commit:

1. present the full diff;
2. initialize the approved local signing identity;
3. provision `fast` models and verify checksums;
4. start only the video workload;
5. generate one fast clip and record cold-start time, generation time, peak
   VRAM, CPU RAM, output metadata, watermark, C2PA verification, and idle stop;
6. stop for review before provisioning the quality-only files;
7. after approval, provision quality files and repeat the measurement.

No runtime checkpoint deletes models, outputs, volumes, or credentials.

## Rollback

Repository rollback reverts only the implementation files and restores the
previous video-stub behavior. Operational rollback is:

```bash
./ai-stack gpu-stop
```

The rollback does not delete downloaded model files, generated clips, C2PA
credentials, NATS state, volumes, or existing ComfyUI data. Removing any of
those requires a separate explicit request naming the exact path or volume.

## Documentation

Update the README, getting-started guide, runbook, workflow README, launcher
help, and model-provisioning documentation with exact commands for:

- model preflight and provisioning;
- starting and checking video services;
- submitting fast and quality jobs;
- polling and cancellation;
- verifying watermark and C2PA data;
- diagnosing missing models, OOM, timeout, and idle-stop behavior;
- adding a future preset safely.

## Sources

- [ComfyUI Wan 2.1 native workflows](https://docs.comfy.org/tutorials/video/wan/wan-video)
- [ComfyUI Wan 2.2 native workflows](https://docs.comfy.org/tutorials/video/wan/wan2_2)
- [Wan 2.1 T2V 1.3B model card](https://huggingface.co/Wan-AI/Wan2.1-T2V-1.3B)
- [Wan 2.2 repository and memory guidance](https://github.com/Wan-Video/Wan2.2)
- [PyTorch 2.7 Blackwell and CUDA 12.8 support](https://pytorch.org/blog/pytorch-2-7/)
- [C2PA MP4/BMFF specification](https://spec.c2pa.org/specifications/specifications/2.0/specs/C2PA_Specification.html)
- [Official c2patool usage](https://opensource.contentauthenticity.org/docs/c2patool/docs/usage/)
- [C2PA X.509 guidance](https://opensource.contentauthenticity.org/docs/c2patool/docs/x_509/)
