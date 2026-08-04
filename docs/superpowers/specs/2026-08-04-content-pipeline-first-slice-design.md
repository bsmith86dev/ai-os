# Content Pipeline — First Slice Design

## Goal

Prove the hardest part of the "content factory" vision — turning one topic
into a finished, watchable video — before automating what topic to pick,
adding music, wiring n8n, or publishing anywhere. This is sub-project 1 of
many; later sub-projects (Topic Discovery, Publisher, Analytics & Learning,
multi-channel config, n8n orchestration, music) each get their own
brainstorm/spec/plan cycle once this one is proven.

**Explicitly out of scope for this slice:**

- Automated topic discovery (Reddit/HN/RSS/trends scraping)
- Background music (MusicGen or any other generator)
- n8n workflow authoring — this runs as a direct script/agent chain in the
  orchestrator; n8n gets layered on top of the same interfaces later
- YouTube (or any) upload/publishing
- Analytics collection and the feedback/learning loop
- Multi-channel "profile" abstraction — this slice hardcodes one niche
  (tech/AI news) and one voice
- Cloned narrator voice (XTTS + consent gating) — Kokoro's generic voice only

**Success criterion:** running `scripts/run-content-pipeline` with a topic
and 1-3 sources produces one `.mp4` (5-10 minutes) with AI-generated visuals,
narration, burned-in subtitles, and no manual editing step in between.

## Architecture

```text
scripts/run-content-pipeline --topic "..." --sources url1,url2,notes.txt
        │
        ▼
  [Research]     fetch + clean each source; ingest into Qdrant via the
                 existing /v1/rag/ingest (for long-term "permanent
                 knowledge" value — see Research stage below for how
                 script-grounding actually works this slice)
        │
        ▼
  [Script]       Outline → Expand → Polish (3 sequential LLM calls through
                 the existing LiteLLM gateway / local Hermes)
        │
        ▼
  [Storyboard]   LLM turns the polished script into a scene list: narration
                 text, visual prompt, media_type (image|video), duration hint
        │
        ▼
  [Assets]       per scene, submit to the EXISTING /v1/generate job queue
                 (image or video per scene's media_type), poll
                 /v1/jobs/{id} to a terminal state
        │
        ▼
  [Voice]        per scene, POST {TTS_BASE}/v1/audio/speech (Kokoro,
                 generic voice) — the returned WAV's real duration becomes
                 the scene's authoritative length
        │
        ▼
  [Subtitles]    POST {STT_BASE}/v1/audio/transcriptions
                 (response_format=verbose_json — new, see below) against
                 each scene's narration WAV for segment timestamps → SRT
        │
        ▼
  [Assembly]     ffmpeg: fit each visual to its scene's real narration
                 duration (loop video / Ken-Burns-hold image as needed),
                 concat scenes, mux narration audio, burn subtitles →
                 final .mp4
```

All GPU-heavy work (image gen, video gen) flows through the job queue and
`gpu_controller.py` that already exist — this pipeline is just another
client of that queue, not a new GPU consumer path. Given the multi-hour GPU
cost of a long-form run (discussed and accepted during brainstorming), the
driver persists progress after every stage and every scene so a run can be
inspected mid-flight or resumed after a crash rather than restarted from
scratch.

## Components

**Note:** the table below reflects the actual shipped file layout, not the
original draft layout. Everything except the four agents that are
genuinely invoked over HTTP (`/v1/agents/{name}/run`) was deliberately
relocated under `scripts/content_pipeline/` rather than
`orchestrator/tools/` — this is intentional seam preservation, not a
deviation: the Future-migration section below already requires the driver
to never import orchestrator internals, which the original
`orchestrator/tools/*` layout would have contradicted the moment the
driver imported them directly instead of calling them over HTTP.

| File | Role |
| --- | --- |
| `scripts/content_pipeline/research.py` | Fetches/cleans each source (URL or pasted text) and calls the existing `/v1/rag/ingest` so it becomes permanent, searchable knowledge. Returns the cleaned text directly to the caller too (see Research stage note). |
| `orchestrator/agents/script_outline.py`, `orchestrator/agents/script_expand.py`, `orchestrator/agents/script_polish.py` | The 3-stage chain (outline → expand → polish), one agent module per stage rather than a single combined `script_writer.py`. Each is a single LiteLLM call; the fetched source text is passed directly as context on the outline and expand calls. Invoked over HTTP via `/v1/agents/{name}/run` (`script-outline`/`script-expand`/`script-polish`), so they genuinely live under `orchestrator/agents/`. |
| `scripts/content_pipeline/script_stages.py` | Driver-side counterpart to the three script-stage agents above: sequences the three HTTP calls in order and persists each stage's output. |
| `scripts/content_pipeline/storyboard.py` | Driver-side counterpart to the storyboard agent below: calls it over HTTP and parses/validates the returned scene-list JSON against the **Scene contract** before persisting it — distinct responsibility from the LLM agent itself. |
| `orchestrator/agents/storyboard.py` | Takes the polished script, returns a JSON scene list matching the **Scene contract** below. Marks scenes as `image` (title/quote cards, cheap) or `video` (everything else, per your choice to keep this long-form video-centric). Also invoked over HTTP via `/v1/agents/{name}/run`. |
| `scripts/content_pipeline/assets.py` | Per scene: `POST /v1/generate` (`type: image` or `type: video`, `preset: fast` for video), poll `GET /v1/jobs/{id}` to terminal, record the asset path. No new GPU-facing code — pure reuse of what already exists. |
| `scripts/content_pipeline/narration.py` | Per scene: `POST {TTS_BASE}/v1/audio/speech` with the scene's narration text, save the WAV, note its exact duration. |
| `scripts/content_pipeline/subtitles.py` | Per scene: `POST {STT_BASE}/v1/audio/transcriptions` with `response_format=verbose_json` (see `services/stt/app.py` row below) against the narration WAV, accumulate into one run-level SRT with correct absolute offsets. |
| `scripts/content_pipeline/assembly.py` | ffmpeg: stretch/loop each scene's visual to its real narration duration, concat, mux narration, burn subtitles, write final `.mp4` under a new `data/content/output/` directory. |
| `scripts/content_pipeline/archive.py` | Post-success only: rsyncs a finished run's work directory to an optionally-configured NAS over SSH and reports success/failure (transfer only — never deletes; see the NAS archival note under Data model below). |
| `scripts/content_pipeline/db.py` | The SQLite state store: schema/connection setup plus one read/write function per table below, used by every stage module and the driver to persist and resume progress. |
| `scripts/run-content-pipeline` | CLI driver. Runs the stages in order, reads/writes the SQLite state below, prints progress, and is safe to re-run against an in-progress run (resumes from the last completed stage/scene). |
| `services/stt/app.py` (modify) | Verified during design review: the existing `/v1/audio/transcriptions` only returns `{"text": ...}` — it discards the per-segment `start`/`end` timestamps `faster-whisper` already computes. Add a `response_format=verbose_json` branch returning `{"text": ..., "segments": [{"start": ..., "end": ..., "text": ...}]}`. Additive only — existing `json`/`text` formats are unchanged, so nothing else that calls this endpoint (e.g. `/v1/voice/turn`) is affected. |

The driver talks to the orchestrator **only through its existing HTTP APIs**
(`/v1/generate`, `/v1/jobs/{id}`, `/v1/rag/ingest`) plus the TTS/STT services'
own OpenAI-compatible endpoints — never by importing orchestrator internals.
That is the deliberate seam for the planned later migration to
`services/content-pipeline/`: lifting the driver into its own container at
that point is a matter of moving a process, not a rewrite.

### Research stage — grounding approach (adjusted after checking the real API)

`/v1/rag/ingest` currently has no tagging or `run_id` metadata field — it's a
flat "upload a document, it joins the general corpus" endpoint, and
`/v1/rag/query` has no way to scope a search to one run's sources. Rather
than extend that API for a single-video proof of concept, this slice:

1. Still calls `/v1/rag/ingest` for each source, so it becomes permanent
   searchable knowledge (matching the long-term "every video becomes
   knowledge" goal) — but doesn't rely on retrieving it back out.
2. Grounds the Outline/Expand stages by passing the fetched, cleaned source
   text **directly as prompt context** — deterministic, no retrieval-ranking
   uncertainty, appropriate for the small, manually-curated source set this
   slice uses.

Adding real `run_id`-scoped retrieval is a natural candidate for a later
slice once Topic Discovery needs to pull from a much larger, unscoped corpus.

## Scene contract

The storyboard agent's output, and the shape every downstream stage consumes:

```json
{
  "scenes": [
    {
      "index": 0,
      "narration_text": "string, what Kokoro will speak",
      "visual_prompt": "string, what ComfyUI will generate",
      "media_type": "image | video",
      "duration_hint_seconds": 5.0
    }
  ]
}
```

`duration_hint_seconds` is advisory only — the real duration used in assembly
always comes from the actual TTS audio length, never the LLM's guess.

## Data model

New SQLite file `data/content/pipeline.sqlite` (own directory, matching the
`data/memory/` pattern — structurally different from the flat event log, so
it gets its own file rather than overloading that schema):

```sql
runs (
  id TEXT PRIMARY KEY,
  topic TEXT NOT NULL,
  niche TEXT NOT NULL DEFAULT 'tech-ai-news',
  status TEXT NOT NULL,              -- researching|scripting|storyboarding|
                                      -- generating|assembling|done|error
  created_at TEXT NOT NULL,
  updated_at TEXT NOT NULL
);

sources (
  run_id TEXT NOT NULL REFERENCES runs(id),
  url_or_text TEXT NOT NULL,
  ingested_at TEXT NOT NULL
);

script (
  run_id TEXT NOT NULL REFERENCES runs(id),
  stage TEXT NOT NULL,               -- outline|expand|polish
  content TEXT NOT NULL,
  created_at TEXT NOT NULL,
  PRIMARY KEY (run_id, stage)
);

scenes (
  run_id TEXT NOT NULL REFERENCES runs(id),
  scene_index INTEGER NOT NULL,
  narration_text TEXT NOT NULL,
  visual_prompt TEXT NOT NULL,
  media_type TEXT NOT NULL,          -- image|video
  job_id TEXT,
  asset_path TEXT,
  audio_path TEXT,
  subtitle_path TEXT,
  duration_seconds REAL,
  status TEXT NOT NULL,              -- pending|submitted|generated|voiced|
                                      -- ready|error
                                      -- (as actually implemented: "submitted"
                                      -- replaces the "generating" name used
                                      -- earlier in this doc, "transcribed" was
                                      -- never a distinct state — subtitle
                                      -- transcription lands straight on
                                      -- "ready" — and "error" is now reachable
                                      -- via the terminal-job-failure fix.
                                      -- "ready" = ready for assembly; kept
                                      -- distinct from runs.status's "done"
                                      -- to avoid confusing scene- and
                                      -- run-level terminal states)
  PRIMARY KEY (run_id, scene_index)
);

final_output (
  run_id TEXT PRIMARY KEY REFERENCES runs(id),
  video_path TEXT NOT NULL,
  sha256 TEXT NOT NULL,
  created_at TEXT NOT NULL
);
```

`status` columns are what make a run resumable: the driver checks each table
for the last completed stage/scene before doing work, rather than assuming a
clean slate.

A completed run also appends one summary event to the existing
`data/memory/events.jsonl` (matching the existing provenance-event pattern)
— the hook for the later "what worked before" learning loop, even though
that loop isn't built yet.

### NAS archival (added in the second fix pass)

A run's per-run work directory (`data/content/work/<run_id>/` — scene
renders, narration WAVs, subtitle JSON, everything `assemble_video` reads)
is not deleted automatically; left alone it grows unbounded across runs.
Once a run finishes successfully (`final_output` already saved), the
driver optionally archives that directory to a NAS over SSH/rsync and
removes the local copy. This is opt-in via env vars — `NAS_HOST`,
`NAS_SSH_USER`, `NAS_ARCHIVE_PATH`, and the optional
`NAS_SSH_IDENTITY_FILE` — following the same local-first pattern as
`OPENAI_API_KEY`/`ANTHROPIC_API_KEY`: if `NAS_HOST` is unset, archival is
skipped entirely (no error) and the work dir stays on local disk, exactly
as before this feature existed. Archival always runs after the run is
already considered successful, so a failed archive attempt is a soft
warning (local copy kept, retry command printed) — it can never turn a
successful run into a failed one. Auth is key-based SSH via the operator's
existing `~/.ssh` config; no password support.

## Error handling

- **Fail closed per scene, not per run.** A scene whose image/video job
  errors (timeout, node error — all already handled by the existing job
  system) stops the pipeline and marks that scene `error`, rather than
  skipping or substituting a placeholder. Re-running the driver resumes from
  that scene once whatever's wrong is fixed.
- **No partial output is ever reported done.** If `ffmpeg` assembly fails,
  no `.mp4` is written to `final_output` — same "never a successful result
  from a failure path" principle the video-gen provenance code already
  follows.
- **Source fetch/ingest failures are fatal before any generation starts** —
  cheaper to fail at minute one than after hours of GPU time on a script
  grounded in incomplete research.

## Testing

- Stage logic (storyboard scene-splitting/validation, duration math, SRT
  timestamp accumulation, SQLite state transitions and resume logic, ffmpeg
  command construction) gets real unit tests with faked HTTP/subprocess
  calls — the same fake-runner pattern already used in
  `tests/test_video_provenance.py`. No real network, GPU, or ffmpeg
  execution in the automated suite.
- A real end-to-end run (actual LLM calls, actual GPU generation, actual
  TTS/STT/ffmpeg) is a manual runtime checkpoint, triggered explicitly —
  same gating pattern used for real model downloads and real GPU generation
  in the video-generation work this design builds on. That checkpoint should
  start with a short 2-3 scene run before committing to a full 5-10 minute
  video, given the hours-long cost of a full run.

## Future migration path

The driver's HTTP-only contract with the orchestrator (never importing
orchestrator internals) is the explicit seam for extracting this into
`services/content-pipeline/` as its own container once the pipeline shape is
proven — a decision already made, not part of this slice's scope.
