# Polished Content Quality Profile Design

## Context

The first local content-pipeline slice is operational and has produced a
bounded runtime proof. Its visuals and generic Kokoro narration are sufficient
to prove the workflow, but not yet the intended quality bar. This phase improves
visual and narration quality before adding discovery, scheduling, publishing,
or analytics.

The existing `fast` behavior remains the default. This design adds an explicit,
opt-in `polished` profile for local quality evaluation. The first polished
implementation uses the models already represented in the repository:

- XTTS-v2 reference-conditioned voice cloning for narration;
- Flux Dev for cinematic photorealistic anchor images; and
- Wan 2.2 quality image-to-video for a bounded number of hero shots.

These are an installed baseline, not a permanent statement that they are the
best available models. Backend selection must remain replaceable so a later,
separate model-evaluation phase can compare current Hugging Face and community
options without restructuring the pipeline.

## Goal

Add a resumable `polished` content-pipeline profile that:

1. narrates with the user's consented local voice reference;
2. produces coherent cinematic-photorealistic visuals;
3. reserves true generated motion for selected hero shots;
4. never runs more than one heavy GPU service at a time;
5. preserves the existing fast path and all existing run data; and
6. fails closed when consent, model, profile, or provenance prerequisites are
   not satisfied.

Success is a bounded three-scene local run whose voice and visuals are judged
materially better than the existing proof while retaining deterministic resume,
artifact integrity, provenance, and heavy-GPU shutdown behavior.

## Scope

### Included

- A persisted `fast|polished` quality-profile choice.
- A model-neutral narration backend contract.
- Consent-gated, reference-conditioned XTTS narration.
- A dedicated `VOICE_CLONE` GPU-controller lane.
- Batched GPU stage ordering to avoid service thrashing.
- A cinematic prompt contract and deterministic visual seeds.
- Flux anchor images for every polished scene.
- Wan 2.2 quality image-to-video for selected hero scenes.
- Consistent 16:9 normalization and restrained still-image motion.
- Independent, resumable voice and visual progress.
- Preflight checks, focused tests, documentation, and a bounded runtime proof.

### Explicitly out of scope

- Monetized or other commercial use of XTTS-v2 outputs.
- Fine-tuning a personal voice model.
- Automated topic discovery, scheduling, publishing, or analytics.
- Background music, lip synchronization, avatar generation, or face cloning.
- Downloading or evaluating additional image, video, or voice models.
- Publicly exposing ComfyUI, XTTS, n8n, or any other local service.
- Silent fallback from cloned narration to a different narrator.
- Rebuilding databases, changing credentials automatically, or modifying
  existing volumes.

## Profile contract

The driver gains an explicit profile selection:

```text
scripts/run-content-pipeline --quality-profile fast|polished ...
```

`fast` remains the default and preserves the current Kokoro, SDXL, and Wan-fast
behavior. `polished` selects the new voice and visual contracts. The chosen
profile and resolved backend identifiers are persisted when the run is created.
A resumed run uses those persisted values and rejects an attempt to change them
mid-run.

Profiles describe capabilities rather than hard-coding model behavior
throughout the driver. At minimum, a resolved profile identifies:

- narration backend and voice-profile ID;
- image workflow;
- hero-video workflow/preset;
- final canvas dimensions;
- hero-shot policy; and
- prompt-contract version.

This indirection is the seam for later model evaluation. Replacing Flux, Wan,
or XTTS should require a new profile/backend registration and migrations only
when stored contract data changes—not a rewrite of storyboard, persistence,
assembly, or consent logic.

## GPU execution architecture

The existing per-scene implementation generates a visual and then immediately
narrates that scene. That ordering is acceptable while narration is CPU-bound,
but would repeatedly switch the single RTX 5090 between ComfyUI and XTTS.

The polished profile instead groups work by heavy-service lane:

```text
Research (CPU)
  -> script and storyboard (managed HERMES lane)
  -> all missing narration (VOICE_CLONE lane)
  -> stop XTTS
  -> all missing anchor images and hero motion (IMAGEGEN lane)
  -> stop ComfyUI
  -> subtitles and assembly (CPU services/tools)
```

The GPU controller gains a `VOICE_CLONE` lane targeting `ai-tts-clone` and
treats it as mutually exclusive with HERMES, CODER, VISION, and IMAGEGEN. The
optional XTTS Compose fragment remains outside the canonical six-file project
because it has explicit consent-variable requirements. The top-level launcher
may safely prepare or start that optional service, but it must not weaken the
canonical configuration or expose XTTS beyond `127.0.0.1`.

The pipeline acquires a bounded lease for each heavy batch, maintains its
heartbeat while work is active, releases it in `finally`, and requests shutdown
after success or failure. A stale, expired, or lost lease stops new work and
leaves persisted progress resumable. No scene causes a ComfyUI-to-XTTS-to-
ComfyUI cycle.

## Voice profile and consent

The approved local voice profile is `self_natural` and lives entirely under the
git-ignored runtime tree:

```text
data/content/voice-profiles/self_natural/
  master.wav
  reference.wav
  profile.json
  consent.token
```

The recorded `master.wav` is archival input and is never read by the runtime
pipeline. The derived `reference.wav` is the exact sample presented to XTTS.
At design time it has been verified as 13.44 seconds of mono 48 kHz, 24-bit PCM
audio with a peak of -8.0 dBFS. No normalization, denoising, compression, or
other processing was applied.

`profile.json` contains only non-secret configuration such as profile version,
opaque subject ID, backend, language, delivery style, reference path, token
path, and use classification. It references `consent.token`; it never embeds
the token. The token file is created with owner-only permissions and is never
passed on a command line, persisted to SQLite, copied into work directories, or
printed.

The existing consent invariants remain mandatory:

- `CONSENT_VOICE_CLONE=1` must be explicitly configured;
- `AIOS_CONSENT_HMAC_KEY` must be present without being printed;
- every request carries a non-expired token cryptographically bound to the
  exact SHA-256 of `reference.wav`; and
- there is no override or silent fallback.

The recommended initial token expiry is one year with a
`local-noncommercial-evaluation` scope. Expiry fails before expensive work and
reports a renewal command without revealing either the token or HMAC key. The
XTTS service continues to delete its temporary sample after synthesis. Audit
records may include timestamp, subject ID, scope, reference/text hashes,
language, expiry, and result, but never raw narration, audio, token, or signing
key material.

### License boundary

XTTS-v2 is distributed under the Coqui Public Model License 1.0.0, which permits
only non-commercial use of the model and its outputs. The polished XTTS backend
is therefore classified as local, non-commercial evaluation only. It must not
become an eligible publishing backend for monetized or other commercial output.

Before monetized publishing is implemented, a separate milestone must evaluate
and approve a commercially usable local voice-cloning backend. That evaluation
must cover license terms, voice quality, consent enforcement, RTX 5090 support,
VRAM, model storage duplication, and migration compatibility with this backend
contract.

Reference: <https://huggingface.co/coqui/XTTS-v2/blob/af32983abed19e169e85e6db7082937323dbe288/LICENSE.txt>

## Narration behavior and quality gate

Polished narration posts multipart requests to the localhost-only XTTS endpoint
using the profile's reference and token. Scene text remains bounded by the
service contract. The returned WAV's measured duration stays authoritative for
visual fitting and subtitle offsets.

Narration is generated for all missing scenes before visual generation begins.
Each completed WAV and its duration are persisted independently, so a later
visual failure does not cause voice regeneration. A failed or rejected clone
request stops the polished run. An operator may explicitly resume with a
documented Kokoro fallback only if the run records that intentional backend
change; fallback must never happen implicitly.

Before full integration, a fixed evaluation passage is synthesized and assessed
for:

- recognizable identity;
- natural conversational-documentary cadence;
- clarity and pronunciation;
- clicks, dropouts, metallic resonance, repeated phonemes, and other artifacts;
- clipped samples and excessive leading/trailing silence; and
- agreement between probed duration and stored metadata.

Objective checks can reject malformed or clipped audio, but the user's
subjective approval is the final voice-quality gate.

## Cinematic visual contract

The initial polished visual mapping is:

```text
supporting scene -> Flux Dev photorealistic anchor image
hero scene       -> Flux Dev anchor -> Wan 2.2 quality image-to-video
final canvas     -> 1280x720, 16:9
```

Every scene receives a structured anchor specification containing:

- primary subject and action;
- environment and time context;
- shot size and camera angle;
- lens/camera character;
- lighting direction and quality;
- restrained color palette and material texture;
- continuity anchors for recurring subjects/locations; and
- motion intent, even when the final asset is a still.

The prompt compiler turns this data into a versioned positive and negative
prompt contract. It avoids relying on repeated generic suffixes such as
"cinematic, highly detailed." Stable seeds, contract version, resolved workflow,
and continuity fields are persisted before submission so retries and resumes
remain reproducible.

### Supporting shots

Supporting shots use their Flux anchor directly. Assembly applies only subtle,
deterministic pan, crop, or zoom motion. Motion parameters are bounded to avoid
the aggressive slideshow effect and are persisted so a resumed assembly is
identical. Still images are fitted to a common 16:9 canvas with crop/pad rules;
they are never stretched.

### Hero shots

A hero shot is reserved for a scene whose meaning depends on visible movement,
not merely because the storyboard agent requested video. The initial policy
allows at most one hero shot per three scenes. Selection is deterministic and
validated after storyboarding.

The approved Flux anchor is used as Wan's image-to-video conditioning input,
rather than submitting an unconstrained text-only video prompt. This preserves
composition and improves cross-stage continuity. Wan output is normalized to
the same 1280x720 canvas without changing playback speed. Narration duration
still controls looping or hold behavior at assembly time.

## Persistence and resume

The current single linear scene status is insufficient once narration and
visual work are batched independently. The schema will add explicit, independently
resumable progress for at least:

- narration submission/completion/error;
- subtitle completion/error;
- anchor submission/completion/error;
- hero-motion submission/completion/error; and
- final scene readiness.

Existing rows are migrated non-destructively from their current status and
paths. No existing output or work artifact is rewritten or removed. Migrations
must be transactional and idempotent.

An external job ID is persisted before polling. Timeouts leave live jobs in a
pollable state; terminal failures clear only the dead job reference needed for
a deliberate retry. Completed audio, anchors, and hero motion are never
resubmitted merely because a later stage failed.

## Preflight and failure handling

Polished preflight runs before heavy GPU startup and verifies:

- the requested profile exists and matches persisted resume state;
- the reference and token resolve beneath the approved profile root without
  unsafe symlink traversal;
- reference format, duration, and hash-bound consent are valid;
- required environment variable names are present without printing values;
- the XTTS optional service definition validates;
- selected Flux and Wan workflow/model prerequisites are present;
- output/work roots remain beneath `data/content/`; and
- required local service endpoints are reachable or have an approved launcher
  path.

Preflight never downloads models, creates credentials, mints consent, or starts
a GPU service. A missing prerequisite returns an exact operator command.

On runtime failure, the active GPU lease is released and the heavy service is
stopped. Persisted artifacts remain available for diagnosis and resume. No
automatic cleanup removes models, volumes, work directories, reference audio,
or prior outputs.

## Provenance and publication safety

Existing generated-media provenance requirements remain mandatory. Final local
proof artifacts retain their hashes and provenance evidence. The run records
the resolved visual and narration backends and the voice profile's use
classification without recording secrets.

This phase does not publish or expose artifacts externally. A future publisher
must reject `local-noncommercial-evaluation` outputs for commercial publishing
unless the narration has been regenerated with an approved commercial backend.

## Testing and verification

Automated tests use fake HTTP, subprocess, Docker, and filesystem boundaries;
they do not invoke a real GPU, model download, credential change, or external
network call. Coverage includes:

- default fast-profile compatibility;
- profile persistence and resume mismatch rejection;
- non-destructive schema migration;
- voice-profile path, permission, token, expiry, and hash validation;
- no secret/token values in logs or process arguments;
- independent narration/visual resume and no duplicate submissions;
- `VOICE_CLONE` exclusivity and lease cleanup;
- deterministic hero selection and one-per-three cap;
- deterministic seeds and prompt compilation;
- Flux-anchor-to-Wan request construction;
- 16:9 fitting without stretch;
- explicit-only Kokoro fallback;
- provenance metadata without biometric material; and
- shutdown behavior on success, rejection, timeout, and interruption.

Manual runtime checkpoints are separately approved and bounded:

1. synthesize one fixed XTTS evaluation passage and obtain user approval;
2. compare a small Flux cinematic-anchor set with the existing SDXL baseline;
3. animate one approved anchor through Wan quality;
4. run one three-scene polished pipeline;
5. verify output streams, duration, hashes, provenance, persisted state, and
   resume behavior; and
6. show Docker/GPU evidence and stop all heavy GPU workloads.

Subjective visual and voice approval belongs to the user; passing automated
checks alone does not establish that the quality goal is met.

## Delivery milestones

1. Profile/persistence foundation.
2. Consent-gated voice lane and evaluation sample.
3. Cinematic still foundation and bounded comparison.
4. Selective hero motion.
5. Bounded three-scene polished runtime proof.

Each milestone keeps the repository runnable, includes focused verification and
documentation, shows its full diff before staging, and receives a suggested
Conventional Commit message. Compose-touching milestones must pass
`./ai-stack config` before commit. No files are staged until the user has read
and acknowledged the relevant diff.

## Rollback

`fast` remains the default throughout. Rolling back the feature consists of
selecting `fast` or reverting the isolated tracked implementation commits. The
optional XTTS container can be stopped without removing it. Runtime profiles,
voice samples, generated artifacts, models, databases, and volumes are never
deleted as part of rollback.

## Required follow-up

Before implementing monetized publishing, run a separate design and benchmark
phase for commercially usable local voice cloning. Before scaling visual
production, run a separate current-model evaluation covering quality,
controllability, license, Blackwell compatibility, VRAM, latency, ComfyUI
integration, and duplicate storage.
