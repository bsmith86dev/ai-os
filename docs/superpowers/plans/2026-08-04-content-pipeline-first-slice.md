# Content Pipeline First Slice Implementation Plan

> **Implementation status (2026-08-09):** The first-slice code landed in
> `838507c` with follow-up corrections in `443177d` and `7566f59`. The
> unchecked boxes below preserve the original prescribed sequence; they are
> not a claim that the code is absent. Current stabilization and runtime-proof
> work is tracked in
> `docs/superpowers/plans/2026-08-09-content-pipeline-stabilization.md`.

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Turn a manually-supplied topic + 1-3 sources into one finished
5-10 minute `.mp4` (AI-generated visuals, Kokoro narration, burned-in
subtitles) via a single CLI command, with no publishing, music, topic
discovery, or n8n involved yet.

**Architecture:** A new `scripts/content_pipeline/` Python package drives
the pipeline as an external process, talking to the orchestrator and to
the TTS/STT services **only over their existing HTTP APIs** (never by
importing orchestrator internals — the deliberate seam for a later
`services/content-pipeline/` extraction). Four new pydantic-ai agents
(script-outline, script-expand, script-polish, storyboard) live inside the
orchestrator, following the exact `orchestrator/agents/<name>.py` +
`register()` pattern already used by `echo`/`research`. All GPU-heavy work
(image/video generation) reuses the existing `/v1/generate` +
`/v1/jobs/{id}` job queue and `gpu_controller.py` — no new GPU-facing code.
Pipeline state lives in a new SQLite file, `data/content/pipeline.sqlite`,
making every run resumable at both the stage and per-scene level.

**Tech Stack:** Python 3 (host — `requests`, `beautifulsoup4`, `sqlite3`,
stdlib `subprocess`/`hashlib`/`argparse`), pydantic-ai (orchestrator-side
agents), FastAPI (existing orchestrator + STT service), ffmpeg/ffprobe
(host), pytest.

**Approved design:**
`docs/superpowers/specs/2026-08-04-content-pipeline-first-slice-design.md`

## Global Constraints

- The CLI driver (`scripts/run-content-pipeline`) and everything under
  `scripts/content_pipeline/` runs on the **host** (matching
  `scripts/provision-video-models`/`scripts/init-c2pa`), not inside a
  container — it must never `import` from `orchestrator/` or `services/`;
  all communication is HTTP against already-published loopback ports
  (`http://127.0.0.1:8001` orchestrator, `:8004` TTS, `:8003` STT) or
  `ORCHESTRATOR_BASE_URL`/`CONTENT_PIPELINE_TTS_BASE`/`CONTENT_PIPELINE_STT_BASE`
  env var overrides.
- No new GPU-facing code — image/video generation is always via the
  existing `POST /v1/generate` + `GET /v1/jobs/{id}` contract.
- No automated topic discovery, music, n8n workflow, YouTube upload, or
  analytics/feedback loop in this plan — explicitly out of scope per the
  design doc.
- Fail closed: a scene whose generation/voice/subtitle step errors stops
  the run and marks that scene `error`; no partial `.mp4` is ever written
  to `final_output`.
- No real network/GPU/ffmpeg execution in the automated test suite —
  every test fakes `requests`/`subprocess` calls, matching the
  `RecordingRunner` pattern in `tests/test_video_provenance.py`.
- `data/content/` is already covered by the repo's blanket `data/`
  gitignore — no new gitignore entry needed.
- Before any commit that touches Compose or `orchestrator/agents/__init__.py`
  import order: run `pytest -q tests/` and `./ai-stack config`.

## File Map

- Modify `services/stt/app.py`: add `response_format=verbose_json` with
  per-segment timestamps.
- Create `tests/test_stt_verbose_json.py`.
- Create `orchestrator/agents/script_outline.py`,
  `orchestrator/agents/script_expand.py`,
  `orchestrator/agents/script_polish.py`,
  `orchestrator/agents/storyboard.py`.
- Modify `orchestrator/agents/__init__.py`: register the 4 new agents.
- Create `tests/test_content_pipeline_agents.py`.
- Create `scripts/content_pipeline/__init__.py`,
  `scripts/content_pipeline/db.py`,
  `scripts/content_pipeline/research.py`,
  `scripts/content_pipeline/script_stages.py`,
  `scripts/content_pipeline/storyboard.py`,
  `scripts/content_pipeline/assets.py`,
  `scripts/content_pipeline/narration.py`,
  `scripts/content_pipeline/subtitles.py`,
  `scripts/content_pipeline/assembly.py`.
- Create `tests/test_content_pipeline_db.py`,
  `tests/test_content_pipeline_research.py`,
  `tests/test_content_pipeline_script_stages.py`,
  `tests/test_content_pipeline_storyboard.py`,
  `tests/test_content_pipeline_assets.py`,
  `tests/test_content_pipeline_narration.py`,
  `tests/test_content_pipeline_subtitles.py`,
  `tests/test_content_pipeline_assembly.py`.
- Create `scripts/run-content-pipeline`.
- Create `tests/test_run_content_pipeline.py`.
- Modify `docs/GETTING_STARTED.md`: new subsection documenting the CLI.

---

### Task 1: STT `verbose_json` response format

**Files:**
- Modify: `services/stt/app.py`
- Create: `tests/test_stt_verbose_json.py`

**Interfaces:**
- Produces: `POST /v1/audio/transcriptions` with
  `response_format=verbose_json` now returns
  `{"text": str, "language": str, "language_probability": float,
  "duration": float, "segments": [{"start": float, "end": float, "text": str}, ...]}`.
  Existing `json`/`text` formats are unchanged.

- [ ] **Step 1: Write the failing test**

`faster_whisper` isn't installed in the host test environment (verified:
`ModuleNotFoundError`), so the test stubs it in `sys.modules` before
loading `services/stt/app.py` via `importlib` (never via `sys.path` +
`import app`, to avoid colliding with any other service's `app.py` module
name in `sys.modules`).

```python
"""services/stt/app.py verbose_json response format."""

from __future__ import annotations

import importlib.util
import sys
import types
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

REPO_ROOT = Path(__file__).resolve().parents[1]


class _FakeSegment:
    def __init__(self, start, end, text):
        self.start = start
        self.end = end
        self.text = text


class _FakeInfo:
    language = "en"
    language_probability = 0.99
    duration = 3.5


class _FakeModel:
    def transcribe(self, path, **kwargs):
        segments = [
            _FakeSegment(0.0, 1.5, "Hello there."),
            _FakeSegment(1.5, 3.5, "This is a test."),
        ]
        return iter(segments), _FakeInfo()


@pytest.fixture
def stt_app(monkeypatch):
    fake_faster_whisper = types.ModuleType("faster_whisper")

    class _UnusedWhisperModel:
        def __init__(self, *a, **kw):
            raise AssertionError("real WhisperModel must never be constructed in tests")

    fake_faster_whisper.WhisperModel = _UnusedWhisperModel
    monkeypatch.setitem(sys.modules, "faster_whisper", fake_faster_whisper)

    spec = importlib.util.spec_from_file_location(
        "aios_test_stt_app", REPO_ROOT / "services" / "stt" / "app.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setattr(module, "_model", _FakeModel())
    return module


def test_verbose_json_includes_segment_timestamps(stt_app, tmp_path):
    client = TestClient(stt_app.app)
    audio = tmp_path / "clip.wav"
    audio.write_bytes(b"fake-wav-bytes")

    with audio.open("rb") as f:
        response = client.post(
            "/v1/audio/transcriptions",
            files={"file": ("clip.wav", f, "audio/wav")},
            data={"response_format": "verbose_json"},
        )

    assert response.status_code == 200
    body = response.json()
    assert body["text"] == "Hello there. This is a test."
    assert body["segments"] == [
        {"start": 0.0, "end": 1.5, "text": "Hello there."},
        {"start": 1.5, "end": 3.5, "text": "This is a test."},
    ]


def test_default_json_format_has_no_segments_key(stt_app, tmp_path):
    client = TestClient(stt_app.app)
    audio = tmp_path / "clip.wav"
    audio.write_bytes(b"fake-wav-bytes")

    with audio.open("rb") as f:
        response = client.post(
            "/v1/audio/transcriptions",
            files={"file": ("clip.wav", f, "audio/wav")},
        )

    assert response.status_code == 200
    assert "segments" not in response.json()


def test_text_format_still_returns_plain_string(stt_app, tmp_path):
    client = TestClient(stt_app.app)
    audio = tmp_path / "clip.wav"
    audio.write_bytes(b"fake-wav-bytes")

    with audio.open("rb") as f:
        response = client.post(
            "/v1/audio/transcriptions",
            files={"file": ("clip.wav", f, "audio/wav")},
            data={"response_format": "text"},
        )

    assert response.status_code == 200
    assert response.text.strip('"') == "Hello there. This is a test."
```

Run: `pytest -q tests/test_stt_verbose_json.py`
Expected: FAIL (`KeyError: 'segments'` on the first test; the other two
should already pass against the current code, confirming the test
fixture itself is sound before you change anything).

- [ ] **Step 2: Implement the minimal change**

In `services/stt/app.py`, replace the transcribe body (materialize
`segments` once so it can be consumed twice, then branch on
`response_format`):

```python
    try:
        segments, info = _model.transcribe(
            tmp_path,
            language=language,
            beam_size=5,
            temperature=temperature,
            vad_filter=True,
        )
        segments = list(segments)
        text = " ".join(s.text.strip() for s in segments)
    finally:
        Path(tmp_path).unlink(missing_ok=True)

    if response_format == "text":
        return text
    if response_format == "verbose_json":
        return {
            "text": text,
            "language": info.language,
            "language_probability": info.language_probability,
            "duration": info.duration,
            "segments": [
                {"start": s.start, "end": s.end, "text": s.text.strip()}
                for s in segments
            ],
        }
    return {
        "text": text,
        "language": info.language,
        "language_probability": info.language_probability,
        "duration": info.duration,
    }
```

- [ ] **Step 3: Run tests to verify they pass**

Run: `pytest -q tests/test_stt_verbose_json.py`
Expected: PASS (3 passed).

- [ ] **Step 4: Commit**

```bash
git add services/stt/app.py tests/test_stt_verbose_json.py
git commit -m "feat(stt): add verbose_json response format with segment timestamps"
```

---

### Task 2: Orchestrator agents — script-outline, script-expand, script-polish, storyboard

**Files:**
- Create: `orchestrator/agents/script_outline.py`
- Create: `orchestrator/agents/script_expand.py`
- Create: `orchestrator/agents/script_polish.py`
- Create: `orchestrator/agents/storyboard.py`
- Modify: `orchestrator/agents/__init__.py`
- Create: `tests/test_content_pipeline_agents.py`

**Interfaces:**
- Produces: four agents registered under `AGENTS["script-outline"]`,
  `AGENTS["script-expand"]`, `AGENTS["script-polish"]`,
  `AGENTS["storyboard"]`, each callable via the existing
  `POST /v1/agents/{name}/run` (`{"input": str}` -> `{"output": str}`).
- The storyboard agent's `output` string must be JSON matching:
  `{"scenes": [{"index": int, "narration_text": str, "visual_prompt": str,
  "media_type": "image"|"video", "duration_hint_seconds": float}, ...]}`
  — enforced only by its system prompt (no structured `output_type`,
  since `/v1/agents/{name}/run` stringifies whatever pydantic-ai returns
  and a plain string is what downstream JSON-parsing code in Task 4
  expects).

- [ ] **Step 1: Write the failing registration test**

```python
"""New orchestrator agents for the content pipeline are registered with
the expected names and are wired to the local-llm model."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "orchestrator"))

from agents import AGENTS  # noqa: E402


def test_script_and_storyboard_agents_are_registered():
    for name in ("script-outline", "script-expand", "script-polish", "storyboard"):
        assert name in AGENTS, f"{name} is not registered in AGENTS"


def test_storyboard_system_prompt_demands_json_only():
    agent = AGENTS["storyboard"]
    prompt = agent._system_prompts[0] if hasattr(agent, "_system_prompts") else ""
    # pydantic-ai stores the static system prompt differently across
    # versions; fall back to the model's own instructions attribute.
    prompt = prompt or getattr(agent, "_instructions", "")
    assert "JSON" in prompt
    assert "media_type" in prompt
```

Run: `pytest -q tests/test_content_pipeline_agents.py`
Expected: FAIL (`assert "script-outline" in AGENTS` — none of the four
names exist yet).

- [ ] **Step 2: Create the three script-writing agents**

`orchestrator/agents/script_outline.py`:

```python
"""Outline agent: first stage of the content pipeline's script-writing
chain. Produces a structured outline (not final prose) from a topic plus
source material — see scripts/content_pipeline/script_stages.py for the
caller that sequences this with script-expand and script-polish."""
from __future__ import annotations

from . import register
from .base import make_agent

agent = make_agent(
    model_name="local-llm",
    system_prompt=(
        "You are a tech/AI news video scriptwriter. Given a topic and "
        "source material, produce a structured outline for a 5-10 minute "
        "narrated video: a numbered list of sections, each with a one- "
        "or two-sentence summary of what it covers. Ground every point "
        "in the provided source material — do not invent facts not "
        "present in the sources. Output the outline only, no preamble."
    ),
)

register("script-outline", agent)
```

`orchestrator/agents/script_expand.py`:

```python
"""Expand agent: second stage of the script-writing chain. Turns an
outline into full narration-ready prose."""
from __future__ import annotations

from . import register
from .base import make_agent

agent = make_agent(
    model_name="local-llm",
    system_prompt=(
        "You are a tech/AI news video scriptwriter. You will be given an "
        "outline and the original source material. Expand the outline "
        "into a complete, natural-sounding narration script meant to be "
        "read aloud by a text-to-speech voice — full sentences, no bullet "
        "points, no stage directions, no scene markers. Stay grounded in "
        "the source material. Output the full script only, no preamble."
    ),
)

register("script-expand", agent)
```

`orchestrator/agents/script_polish.py`:

```python
"""Polish agent: third and final script-writing stage. Rewrites the full
draft for retention/clarity/light SEO phrasing — folding what would
otherwise be separate retention/humor/SEO stages into one pass, per the
first-slice design's simplified 3-stage chain."""
from __future__ import annotations

from . import register
from .base import make_agent

agent = make_agent(
    model_name="local-llm",
    system_prompt=(
        "You are a video script editor. You will be given a full draft "
        "narration script. Rewrite it for a YouTube audience: tighten "
        "pacing, add a strong hook in the first two sentences, vary "
        "sentence rhythm so it doesn't sound robotic when read aloud, and "
        "naturally include a few keywords a viewer searching for this "
        "topic would use. Do not change any facts from the draft. Output "
        "the final polished script only, no preamble, no notes."
    ),
)

register("script-polish", agent)
```

`orchestrator/agents/storyboard.py`:

```python
"""Storyboard agent: turns a finished narration script into a strict
JSON scene list. No tools — pure text-to-JSON transformation.

Downstream code (scripts/content_pipeline/storyboard.py) parses this
agent's raw text output as JSON; the system prompt is the only thing
enforcing the contract, so it must be unambiguous about format."""
from __future__ import annotations

from . import register
from .base import make_agent

agent = make_agent(
    model_name="local-llm",
    system_prompt=(
        "You turn a finished video narration script into a storyboard. "
        "Split the script into scenes of roughly 5-15 seconds of "
        "narration each. For each scene, decide whether it needs a full "
        "video clip (media_type: \"video\") for dynamic/demonstrative "
        "content, or a single still image (media_type: \"image\") for "
        "title cards, quotes, or simple exposition — prefer video for "
        "most scenes.\n\n"
        "Output ONLY a single JSON object, no markdown code fences, no "
        "commentary before or after, matching exactly this shape:\n"
        '{"scenes": [{"index": 0, "narration_text": "...", '
        '"visual_prompt": "...", "media_type": "video", '
        '"duration_hint_seconds": 8.0}, ...]}\n\n'
        "narration_text must be the exact words to be spoken for that "
        "scene, taken verbatim from the input script (do not paraphrase "
        "or summarize — every word of the input script must appear in "
        "exactly one scene's narration_text). visual_prompt must be a "
        "vivid, concrete visual description suitable for an image/video "
        "generation model — not the narration text. index must start at "
        "0 and increase by 1 with no gaps."
    ),
)

register("storyboard", agent)
```

In `orchestrator/agents/__init__.py`, add the four new imports next to
the existing ones:

```python
from . import echo      # noqa: E402,F401
from . import research  # noqa: E402,F401
from . import script_outline  # noqa: E402,F401
from . import script_expand   # noqa: E402,F401
from . import script_polish   # noqa: E402,F401
from . import storyboard      # noqa: E402,F401
```

- [ ] **Step 3: Run tests to verify they pass**

Run: `pytest -q tests/test_content_pipeline_agents.py`
Expected: PASS (2 passed). If the system-prompt introspection test fails
because pydantic-ai's internal attribute name differs from
`_system_prompts`/`_instructions` in your installed version, replace the
attribute lookup with whatever the installed `pydantic_ai.Agent` actually
exposes (check with `python3 -c "from pydantic_ai import Agent; print([a for a in dir(Agent) if 'prompt' in a.lower() or 'instr' in a.lower()])"`
inside the orchestrator's environment) — do not weaken the assertion to
always pass.

- [ ] **Step 4: Run the full existing agent-related suite to check nothing broke**

Run: `pytest -q tests/ -k agent`
Expected: PASS, no regressions in any existing `/v1/agents` tests.

- [ ] **Step 5: Commit**

```bash
git add orchestrator/agents/script_outline.py orchestrator/agents/script_expand.py \
  orchestrator/agents/script_polish.py orchestrator/agents/storyboard.py \
  orchestrator/agents/__init__.py tests/test_content_pipeline_agents.py
git commit -m "feat(agents): add script-writing and storyboard agents for the content pipeline"
```

---

### Task 3: SQLite state store

**Files:**
- Create: `scripts/content_pipeline/__init__.py`
- Create: `scripts/content_pipeline/db.py`
- Create: `tests/test_content_pipeline_db.py`

**Interfaces:**
- Produces: `connect(db_path=None) -> sqlite3.Connection` (row_factory =
  `sqlite3.Row`, schema ensured); `create_run`, `get_run`,
  `update_run_status`, `add_source`, `get_sources`,
  `save_source_cleaned_text`, `save_script_stage`, `get_script_stage`,
  `save_scenes`, `get_scenes`, `update_scene`, `save_final_output`,
  `get_final_output` — exact signatures in Step 3.
- `runs.status` values used by later tasks: `researching`, `scripting`,
  `storyboarding`, `generating`, `assembling`, `done`, `error`.
- `scenes.status` values used by later tasks: `pending`, `generated`,
  `voiced`, `ready`, `error`.

- [ ] **Step 1: Write the failing test**

```python
"""SQLite state store for the content pipeline."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from content_pipeline import db  # noqa: E402


def test_create_and_get_run(tmp_path):
    conn = db.connect(tmp_path / "pipeline.sqlite")
    db.create_run(conn, "run-1", "Pi-hole 6 Released", "tech-ai-news")

    run = db.get_run(conn, "run-1")

    assert run["id"] == "run-1"
    assert run["topic"] == "Pi-hole 6 Released"
    assert run["niche"] == "tech-ai-news"
    assert run["status"] == "researching"
    assert db.get_run(conn, "missing") is None


def test_update_run_status(tmp_path):
    conn = db.connect(tmp_path / "pipeline.sqlite")
    db.create_run(conn, "run-1", "Topic", "tech-ai-news")

    db.update_run_status(conn, "run-1", "scripting")

    assert db.get_run(conn, "run-1")["status"] == "scripting"


def test_sources_round_trip_in_order(tmp_path):
    conn = db.connect(tmp_path / "pipeline.sqlite")
    db.create_run(conn, "run-1", "Topic", "tech-ai-news")
    db.add_source(conn, "run-1", 0, "https://example.com/a")
    db.add_source(conn, "run-1", 1, "pasted notes")

    sources = db.get_sources(conn, "run-1")

    assert [s["url_or_text"] for s in sources] == ["https://example.com/a", "pasted notes"]
    assert all(s["cleaned_text"] is None for s in sources)

    db.save_source_cleaned_text(conn, "run-1", 0, "cleaned article text")
    sources = db.get_sources(conn, "run-1")
    assert sources[0]["cleaned_text"] == "cleaned article text"
    assert sources[0]["ingested_at"] is not None
    assert sources[1]["cleaned_text"] is None


def test_script_stage_round_trip(tmp_path):
    conn = db.connect(tmp_path / "pipeline.sqlite")
    db.create_run(conn, "run-1", "Topic", "tech-ai-news")

    assert db.get_script_stage(conn, "run-1", "outline") is None

    db.save_script_stage(conn, "run-1", "outline", "1. intro\n2. body")
    db.save_script_stage(conn, "run-1", "outline", "revised outline")  # overwrite

    assert db.get_script_stage(conn, "run-1", "outline") == "revised outline"


def test_save_scenes_is_idempotent_for_resume(tmp_path):
    conn = db.connect(tmp_path / "pipeline.sqlite")
    db.create_run(conn, "run-1", "Topic", "tech-ai-news")
    scenes = [
        {"index": 0, "narration_text": "Hello", "visual_prompt": "a boat", "media_type": "video"},
        {"index": 1, "narration_text": "World", "visual_prompt": "a title card", "media_type": "image"},
    ]

    db.save_scenes(conn, "run-1", scenes)
    db.save_scenes(conn, "run-1", scenes)  # simulate a resumed run re-calling this

    stored = db.get_scenes(conn, "run-1")
    assert len(stored) == 2
    assert stored[0]["status"] == "pending"
    assert stored[1]["media_type"] == "image"


def test_update_scene_sets_arbitrary_fields(tmp_path):
    conn = db.connect(tmp_path / "pipeline.sqlite")
    db.create_run(conn, "run-1", "Topic", "tech-ai-news")
    db.save_scenes(conn, "run-1", [
        {"index": 0, "narration_text": "Hello", "visual_prompt": "a boat", "media_type": "video"},
    ])

    db.update_scene(conn, "run-1", 0, asset_path="/tmp/a.mp4", status="generated")

    scene = db.get_scenes(conn, "run-1")[0]
    assert scene["asset_path"] == "/tmp/a.mp4"
    assert scene["status"] == "generated"
    assert scene["duration_seconds"] is None


def test_final_output_round_trip(tmp_path):
    conn = db.connect(tmp_path / "pipeline.sqlite")
    db.create_run(conn, "run-1", "Topic", "tech-ai-news")

    assert db.get_final_output(conn, "run-1") is None

    db.save_final_output(conn, "run-1", "/data/content/output/run-1.mp4", "deadbeef")

    output = db.get_final_output(conn, "run-1")
    assert output["video_path"] == "/data/content/output/run-1.mp4"
    assert output["sha256"] == "deadbeef"


def test_connect_creates_parent_directory(tmp_path):
    nested = tmp_path / "nested" / "dir" / "pipeline.sqlite"

    db.connect(nested)

    assert nested.exists()
```

Run: `pytest -q tests/test_content_pipeline_db.py`
Expected: FAIL (`ModuleNotFoundError: No module named 'content_pipeline'`).

- [ ] **Step 2: Create the empty package**

`scripts/content_pipeline/__init__.py`:

```python
"""Content pipeline first slice: topic + sources -> assembled video.

See docs/superpowers/specs/2026-08-04-content-pipeline-first-slice-design.md
for the full design. Every module here talks to the orchestrator/TTS/STT
services only over HTTP — never by importing their internals."""
```

- [ ] **Step 3: Implement the state store**

`scripts/content_pipeline/db.py`:

```python
"""SQLite state store for the content pipeline first slice.

Mirrors the connect-per-call, executescript-schema pattern already used
by orchestrator/memory/episodic.py, but does NOT swallow exceptions —
pipeline failures must be visible to the CLI driver, not silently
dropped."""
from __future__ import annotations

import datetime as dt
import os
import sqlite3
from pathlib import Path
from typing import Any

DEFAULT_DB_PATH = Path(__file__).resolve().parents[2] / "data" / "content" / "pipeline.sqlite"

_SCHEMA = """
CREATE TABLE IF NOT EXISTS runs (
    id TEXT PRIMARY KEY,
    topic TEXT NOT NULL,
    niche TEXT NOT NULL DEFAULT 'tech-ai-news',
    status TEXT NOT NULL,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS sources (
    run_id TEXT NOT NULL REFERENCES runs(id),
    source_index INTEGER NOT NULL,
    url_or_text TEXT NOT NULL,
    cleaned_text TEXT,
    ingested_at TEXT,
    PRIMARY KEY (run_id, source_index)
);

CREATE TABLE IF NOT EXISTS script (
    run_id TEXT NOT NULL REFERENCES runs(id),
    stage TEXT NOT NULL,
    content TEXT NOT NULL,
    created_at TEXT NOT NULL,
    PRIMARY KEY (run_id, stage)
);

CREATE TABLE IF NOT EXISTS scenes (
    run_id TEXT NOT NULL REFERENCES runs(id),
    scene_index INTEGER NOT NULL,
    narration_text TEXT NOT NULL,
    visual_prompt TEXT NOT NULL,
    media_type TEXT NOT NULL,
    job_id TEXT,
    asset_path TEXT,
    audio_path TEXT,
    subtitle_path TEXT,
    duration_seconds REAL,
    status TEXT NOT NULL,
    PRIMARY KEY (run_id, scene_index)
);

CREATE TABLE IF NOT EXISTS final_output (
    run_id TEXT PRIMARY KEY REFERENCES runs(id),
    video_path TEXT NOT NULL,
    sha256 TEXT NOT NULL,
    created_at TEXT NOT NULL
);
"""


def _now() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat()


def connect(db_path: Path | str | None = None) -> sqlite3.Connection:
    # Reads CONTENT_PIPELINE_DB fresh on every call (not a module-level
    # constant) so it responds correctly to monkeypatch.setenv() even
    # when this module was already imported by an earlier test file in
    # the same pytest session.
    if db_path is None:
        db_path = os.getenv("CONTENT_PIPELINE_DB", str(DEFAULT_DB_PATH))
    path = Path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path)
    conn.row_factory = sqlite3.Row
    conn.executescript(_SCHEMA)
    return conn


def create_run(conn: sqlite3.Connection, run_id: str, topic: str, niche: str) -> None:
    now = _now()
    conn.execute(
        "INSERT INTO runs (id, topic, niche, status, created_at, updated_at) "
        "VALUES (?, ?, ?, 'researching', ?, ?)",
        (run_id, topic, niche, now, now),
    )
    conn.commit()


def get_run(conn: sqlite3.Connection, run_id: str) -> dict[str, Any] | None:
    row = conn.execute("SELECT * FROM runs WHERE id = ?", (run_id,)).fetchone()
    return dict(row) if row else None


def update_run_status(conn: sqlite3.Connection, run_id: str, status: str) -> None:
    conn.execute(
        "UPDATE runs SET status = ?, updated_at = ? WHERE id = ?",
        (status, _now(), run_id),
    )
    conn.commit()


def add_source(conn: sqlite3.Connection, run_id: str, source_index: int, url_or_text: str) -> None:
    conn.execute(
        "INSERT INTO sources (run_id, source_index, url_or_text) VALUES (?, ?, ?)",
        (run_id, source_index, url_or_text),
    )
    conn.commit()


def get_sources(conn: sqlite3.Connection, run_id: str) -> list[dict[str, Any]]:
    rows = conn.execute(
        "SELECT * FROM sources WHERE run_id = ? ORDER BY source_index",
        (run_id,),
    ).fetchall()
    return [dict(r) for r in rows]


def save_source_cleaned_text(conn: sqlite3.Connection, run_id: str, source_index: int, cleaned_text: str) -> None:
    conn.execute(
        "UPDATE sources SET cleaned_text = ?, ingested_at = ? WHERE run_id = ? AND source_index = ?",
        (cleaned_text, _now(), run_id, source_index),
    )
    conn.commit()


def save_script_stage(conn: sqlite3.Connection, run_id: str, stage: str, content: str) -> None:
    conn.execute(
        "INSERT OR REPLACE INTO script (run_id, stage, content, created_at) VALUES (?, ?, ?, ?)",
        (run_id, stage, content, _now()),
    )
    conn.commit()


def get_script_stage(conn: sqlite3.Connection, run_id: str, stage: str) -> str | None:
    row = conn.execute(
        "SELECT content FROM script WHERE run_id = ? AND stage = ?",
        (run_id, stage),
    ).fetchone()
    return row["content"] if row else None


def save_scenes(conn: sqlite3.Connection, run_id: str, scenes: list[dict[str, Any]]) -> None:
    """Bulk-insert the storyboard's scenes. No-ops if scenes already exist
    for this run, so a resumed run can call this again safely."""
    existing = conn.execute(
        "SELECT COUNT(*) AS n FROM scenes WHERE run_id = ?", (run_id,)
    ).fetchone()["n"]
    if existing:
        return
    for scene in scenes:
        conn.execute(
            "INSERT INTO scenes "
            "  (run_id, scene_index, narration_text, visual_prompt, media_type, status) "
            "VALUES (?, ?, ?, ?, ?, 'pending')",
            (
                run_id, scene["index"], scene["narration_text"],
                scene["visual_prompt"], scene["media_type"],
            ),
        )
    conn.commit()


def get_scenes(conn: sqlite3.Connection, run_id: str) -> list[dict[str, Any]]:
    rows = conn.execute(
        "SELECT * FROM scenes WHERE run_id = ? ORDER BY scene_index",
        (run_id,),
    ).fetchall()
    return [dict(r) for r in rows]


def update_scene(conn: sqlite3.Connection, run_id: str, scene_index: int, **fields: Any) -> None:
    if not fields:
        return
    columns = ", ".join(f"{key} = ?" for key in fields)
    values = list(fields.values()) + [run_id, scene_index]
    conn.execute(
        f"UPDATE scenes SET {columns} WHERE run_id = ? AND scene_index = ?",
        values,
    )
    conn.commit()


def save_final_output(conn: sqlite3.Connection, run_id: str, video_path: str, sha256: str) -> None:
    conn.execute(
        "INSERT OR REPLACE INTO final_output (run_id, video_path, sha256, created_at) VALUES (?, ?, ?, ?)",
        (run_id, video_path, sha256, _now()),
    )
    conn.commit()


def get_final_output(conn: sqlite3.Connection, run_id: str) -> dict[str, Any] | None:
    row = conn.execute("SELECT * FROM final_output WHERE run_id = ?", (run_id,)).fetchone()
    return dict(row) if row else None
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest -q tests/test_content_pipeline_db.py`
Expected: PASS (8 passed).

- [ ] **Step 5: Commit**

```bash
git add scripts/content_pipeline/__init__.py scripts/content_pipeline/db.py \
  tests/test_content_pipeline_db.py
git commit -m "feat(content-pipeline): add SQLite state store"
```

---

### Task 4: Research stage

**Files:**
- Create: `scripts/content_pipeline/research.py`
- Create: `tests/test_content_pipeline_research.py`

**Interfaces:**
- Consumes: `db.get_sources`, `db.save_source_cleaned_text` (Task 3).
- Produces: `is_url(value: str) -> bool`; `fetch_and_clean(url: str) -> str`;
  `ingest_text(orchestrator_base_url: str, run_id: str, index: int, text: str) -> None`;
  `gather_sources(orchestrator_base_url: str, conn: sqlite3.Connection, run_id: str) -> list[str]`
  — returns cleaned texts in source order, used as prompt context by
  Task 5's script chain.

- [ ] **Step 1: Write the failing test**

```python
"""Research stage: fetch/clean sources, ingest into RAG, persist cleaned text."""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from content_pipeline import db, research  # noqa: E402


def test_is_url():
    assert research.is_url("https://example.com/a")
    assert research.is_url("http://example.com/a")
    assert not research.is_url("just some pasted notes")
    assert not research.is_url("  ")


def test_fetch_and_clean_strips_scripts_and_nav(monkeypatch):
    html = (
        "<html><body>"
        "<nav>Home | About</nav>"
        "<script>evil()</script>"
        "<style>.x{color:red}</style>"
        "<article><h1>Pi-hole 6 Released</h1><p>It has a new UI.</p></article>"
        "<footer>copyright</footer>"
        "</body></html>"
    )

    def fake_get(url, timeout, headers):
        assert url == "https://example.com/pihole6"
        return SimpleNamespace(text=html, raise_for_status=lambda: None)

    monkeypatch.setattr(research.requests, "get", fake_get)

    cleaned = research.fetch_and_clean("https://example.com/pihole6")

    assert "Pi-hole 6 Released" in cleaned
    assert "new UI" in cleaned
    assert "evil()" not in cleaned
    assert "copyright" not in cleaned
    assert "Home | About" not in cleaned


def test_ingest_text_posts_multipart_file(monkeypatch):
    captured = {}

    def fake_post(url, files, timeout):
        captured["url"] = url
        captured["files"] = files
        return SimpleNamespace(raise_for_status=lambda: None)

    monkeypatch.setattr(research.requests, "post", fake_post)

    research.ingest_text("http://127.0.0.1:8001", "run-1", 0, "cleaned text")

    assert captured["url"] == "http://127.0.0.1:8001/v1/rag/ingest"
    filename, _stream, content_type = captured["files"]["file"]
    assert filename == "content-pipeline-run-1-source-0.txt"
    assert content_type == "text/plain"


def test_gather_sources_fetches_ingests_and_persists(tmp_path, monkeypatch):
    conn = db.connect(tmp_path / "pipeline.sqlite")
    db.create_run(conn, "run-1", "Topic", "tech-ai-news")
    db.add_source(conn, "run-1", 0, "https://example.com/a")
    db.add_source(conn, "run-1", 1, "pasted notes about the topic")

    monkeypatch.setattr(research, "fetch_and_clean", lambda url: f"cleaned:{url}")
    ingested = []
    monkeypatch.setattr(
        research, "ingest_text",
        lambda base, run_id, index, text: ingested.append((run_id, index, text)),
    )

    texts = research.gather_sources("http://127.0.0.1:8001", conn, "run-1")

    assert texts == ["cleaned:https://example.com/a", "pasted notes about the topic"]
    assert ingested == [
        ("run-1", 0, "cleaned:https://example.com/a"),
        ("run-1", 1, "pasted notes about the topic"),
    ]
    stored = db.get_sources(conn, "run-1")
    assert stored[0]["cleaned_text"] == "cleaned:https://example.com/a"
    assert stored[1]["cleaned_text"] == "pasted notes about the topic"


def test_gather_sources_skips_already_cleaned_sources_on_resume(tmp_path, monkeypatch):
    conn = db.connect(tmp_path / "pipeline.sqlite")
    db.create_run(conn, "run-1", "Topic", "tech-ai-news")
    db.add_source(conn, "run-1", 0, "https://example.com/a")
    db.save_source_cleaned_text(conn, "run-1", 0, "already cleaned")

    def fail_fetch(url):
        raise AssertionError("should not re-fetch an already-cleaned source")

    monkeypatch.setattr(research, "fetch_and_clean", fail_fetch)
    monkeypatch.setattr(research, "ingest_text", lambda *a, **kw: None)

    texts = research.gather_sources("http://127.0.0.1:8001", conn, "run-1")

    assert texts == ["already cleaned"]


def test_gather_sources_raises_on_no_sources(tmp_path):
    conn = db.connect(tmp_path / "pipeline.sqlite")
    db.create_run(conn, "run-1", "Topic", "tech-ai-news")

    with pytest.raises(ValueError, match="no sources"):
        research.gather_sources("http://127.0.0.1:8001", conn, "run-1")
```

Run: `pytest -q tests/test_content_pipeline_research.py`
Expected: FAIL (`ModuleNotFoundError: No module named 'content_pipeline.research'`
or `AttributeError` — the module doesn't exist yet).

- [ ] **Step 2: Implement the research stage**

`scripts/content_pipeline/research.py`:

```python
"""Fetches/cleans manually-supplied sources (URLs or literal text) and
ingests each into the existing RAG pipeline for long-term retrieval,
while returning the cleaned text directly for prompt-grounding this run.

See the design spec's "Research stage" section for why retrieval isn't
used for grounding in this first slice (/v1/rag/ingest has no run-scoped
tagging yet)."""
from __future__ import annotations

import io
import sqlite3

import requests
from bs4 import BeautifulSoup

from . import db

_FETCH_TIMEOUT = 20
_INGEST_TIMEOUT = 180
_MAX_CHARS = 50_000


def is_url(value: str) -> bool:
    return value.strip().lower().startswith(("http://", "https://"))


def fetch_and_clean(url: str) -> str:
    response = requests.get(
        url,
        timeout=_FETCH_TIMEOUT,
        headers={"User-Agent": "ai-os-content-pipeline/1.0 (local; single-operator)"},
    )
    response.raise_for_status()
    soup = BeautifulSoup(response.text, "lxml")
    for tag in soup(["script", "style", "nav", "footer", "header"]):
        tag.decompose()
    text = " ".join(soup.get_text(separator=" ").split())
    return text[:_MAX_CHARS]


def ingest_text(orchestrator_base_url: str, run_id: str, index: int, text: str) -> None:
    filename = f"content-pipeline-{run_id}-source-{index}.txt"
    response = requests.post(
        f"{orchestrator_base_url}/v1/rag/ingest",
        files={"file": (filename, io.BytesIO(text.encode("utf-8")), "text/plain")},
        timeout=_INGEST_TIMEOUT,
    )
    response.raise_for_status()


def gather_sources(orchestrator_base_url: str, conn: sqlite3.Connection, run_id: str) -> list[str]:
    """Fetch/clean every source for `run_id`, ingest each, persist the
    cleaned text, and return the cleaned texts in source order. Sources
    that already have cleaned_text (a resumed run) are not re-fetched."""
    raw_sources = db.get_sources(conn, run_id)
    if not raw_sources:
        raise ValueError(f"run {run_id} has no sources to research")

    cleaned_texts = []
    for source in raw_sources:
        index = source["source_index"]
        url_or_text = source["url_or_text"]
        if source["cleaned_text"] is not None:
            cleaned_texts.append(source["cleaned_text"])
            continue
        cleaned = fetch_and_clean(url_or_text) if is_url(url_or_text) else url_or_text.strip()
        if not cleaned:
            raise ValueError(f"source {index} produced no usable text: {url_or_text!r}")
        ingest_text(orchestrator_base_url, run_id, index, cleaned)
        db.save_source_cleaned_text(conn, run_id, index, cleaned)
        cleaned_texts.append(cleaned)
    return cleaned_texts
```

- [ ] **Step 3: Run tests to verify they pass**

Run: `pytest -q tests/test_content_pipeline_research.py`
Expected: PASS (6 passed).

- [ ] **Step 4: Commit**

```bash
git add scripts/content_pipeline/research.py tests/test_content_pipeline_research.py
git commit -m "feat(content-pipeline): add research stage (fetch, clean, ingest)"
```

---

### Task 5: Script-writing chain caller

**Files:**
- Create: `scripts/content_pipeline/script_stages.py`
- Create: `tests/test_content_pipeline_script_stages.py`

**Interfaces:**
- Consumes: `db.save_script_stage` (Task 3); calls
  `POST {orchestrator_base_url}/v1/agents/{script-outline,script-expand,script-polish}/run`
  (Task 2).
- Produces: `run_script_chain(orchestrator_base_url: str, conn: sqlite3.Connection, run_id: str, topic: str, source_texts: list[str]) -> str`
  — returns the polished script text, used by Task 6's storyboard stage.

- [ ] **Step 1: Write the failing test**

```python
"""Sequences the outline -> expand -> polish agent calls and persists
each stage's output."""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from content_pipeline import db, script_stages  # noqa: E402


def test_run_script_chain_calls_agents_in_order_and_persists_each_stage(tmp_path, monkeypatch):
    conn = db.connect(tmp_path / "pipeline.sqlite")
    db.create_run(conn, "run-1", "Pi-hole 6 Released", "tech-ai-news")

    calls = []

    def fake_post(url, json, timeout):
        calls.append((url, json["input"]))
        name = url.rsplit("/", 2)[1]
        outputs = {
            "script-outline": "1. intro\n2. body",
            "script-expand": "Full draft prose.",
            "script-polish": "Polished final script.",
        }
        return SimpleNamespace(
            raise_for_status=lambda: None,
            json=lambda: {"output": outputs[name]},
        )

    monkeypatch.setattr(script_stages.requests, "post", fake_post)

    polished = script_stages.run_script_chain(
        "http://127.0.0.1:8001", conn, "run-1", "Pi-hole 6 Released", ["source text"],
    )

    assert polished == "Polished final script."
    assert [c[0] for c in calls] == [
        "http://127.0.0.1:8001/v1/agents/script-outline/run",
        "http://127.0.0.1:8001/v1/agents/script-expand/run",
        "http://127.0.0.1:8001/v1/agents/script-polish/run",
    ]
    assert "Pi-hole 6 Released" in calls[0][1]
    assert "source text" in calls[0][1]
    assert "1. intro" in calls[1][1]  # expand sees the outline
    assert calls[2][1] == "Full draft prose."  # polish sees only the draft

    assert db.get_script_stage(conn, "run-1", "outline") == "1. intro\n2. body"
    assert db.get_script_stage(conn, "run-1", "expand") == "Full draft prose."
    assert db.get_script_stage(conn, "run-1", "polish") == "Polished final script."


def test_run_script_chain_raises_on_empty_agent_output(tmp_path, monkeypatch):
    conn = db.connect(tmp_path / "pipeline.sqlite")
    db.create_run(conn, "run-1", "Topic", "tech-ai-news")

    monkeypatch.setattr(
        script_stages.requests, "post",
        lambda url, json, timeout: SimpleNamespace(
            raise_for_status=lambda: None, json=lambda: {"output": "   "},
        ),
    )

    with pytest.raises(ValueError, match="empty output"):
        script_stages.run_script_chain("http://127.0.0.1:8001", conn, "run-1", "Topic", [])
```

Run: `pytest -q tests/test_content_pipeline_script_stages.py`
Expected: FAIL (module doesn't exist).

- [ ] **Step 2: Implement**

`scripts/content_pipeline/script_stages.py`:

```python
"""Sequences the three script-writing agent calls (outline -> expand ->
polish) over HTTP against the orchestrator's /v1/agents/{name}/run, and
persists each stage's output for resumability."""
from __future__ import annotations

import sqlite3

import requests

from . import db

_TIMEOUT = 300


def _run_agent(orchestrator_base_url: str, name: str, input_text: str) -> str:
    response = requests.post(
        f"{orchestrator_base_url}/v1/agents/{name}/run",
        json={"input": input_text},
        timeout=_TIMEOUT,
    )
    response.raise_for_status()
    output = response.json()["output"]
    if not output or not output.strip():
        raise ValueError(f"agent {name!r} returned empty output")
    return output


def run_script_chain(
    orchestrator_base_url: str,
    conn: sqlite3.Connection,
    run_id: str,
    topic: str,
    source_texts: list[str],
) -> str:
    sources_block = "\n\n---\n\n".join(source_texts) if source_texts else "(no sources provided)"

    outline_input = f"Topic: {topic}\n\nSource material:\n{sources_block}"
    outline = _run_agent(orchestrator_base_url, "script-outline", outline_input)
    db.save_script_stage(conn, run_id, "outline", outline)

    expand_input = f"Outline:\n{outline}\n\nSource material:\n{sources_block}"
    expanded = _run_agent(orchestrator_base_url, "script-expand", expand_input)
    db.save_script_stage(conn, run_id, "expand", expanded)

    polished = _run_agent(orchestrator_base_url, "script-polish", expanded)
    db.save_script_stage(conn, run_id, "polish", polished)

    return polished
```

- [ ] **Step 3: Run tests to verify they pass**

Run: `pytest -q tests/test_content_pipeline_script_stages.py`
Expected: PASS (2 passed).

- [ ] **Step 4: Commit**

```bash
git add scripts/content_pipeline/script_stages.py tests/test_content_pipeline_script_stages.py
git commit -m "feat(content-pipeline): add script-writing chain caller"
```

---

### Task 6: Storyboard stage (call + parse + validate)

**Files:**
- Create: `scripts/content_pipeline/storyboard.py`
- Create: `tests/test_content_pipeline_storyboard.py`

**Interfaces:**
- Calls `POST {orchestrator_base_url}/v1/agents/storyboard/run` (Task 2).
- Produces: `parse_storyboard(raw_output: str) -> list[dict]` (pure
  function, no I/O) and `generate_storyboard(orchestrator_base_url: str, script_text: str) -> list[dict]`.
  Each returned scene dict has exactly the keys `index`, `narration_text`,
  `visual_prompt`, `media_type`, `duration_hint_seconds` — this is the
  list `db.save_scenes` (Task 3) consumes.

- [ ] **Step 1: Write the failing test**

```python
"""Storyboard stage: call the agent, parse and validate its JSON output."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from content_pipeline import storyboard  # noqa: E402

_VALID_SCENES = {
    "scenes": [
        {"index": 0, "narration_text": "Hello.", "visual_prompt": "a boat", "media_type": "video", "duration_hint_seconds": 5.0},
        {"index": 1, "narration_text": "World.", "visual_prompt": "title card", "media_type": "image", "duration_hint_seconds": 3.0},
    ]
}


def test_parse_storyboard_returns_scenes_for_valid_json():
    scenes = storyboard.parse_storyboard(json.dumps(_VALID_SCENES))

    assert len(scenes) == 2
    assert scenes[0]["media_type"] == "video"
    assert scenes[1]["media_type"] == "image"


def test_parse_storyboard_rejects_invalid_json():
    with pytest.raises(ValueError, match="valid JSON"):
        storyboard.parse_storyboard("not json at all")


def test_parse_storyboard_rejects_missing_scenes_key():
    with pytest.raises(ValueError, match="no scenes list"):
        storyboard.parse_storyboard(json.dumps({"foo": "bar"}))


def test_parse_storyboard_rejects_empty_scenes_list():
    with pytest.raises(ValueError, match="no scenes list"):
        storyboard.parse_storyboard(json.dumps({"scenes": []}))


def test_parse_storyboard_rejects_missing_keys():
    bad = {"scenes": [{"index": 0, "narration_text": "Hi", "media_type": "video"}]}
    with pytest.raises(ValueError, match="missing keys"):
        storyboard.parse_storyboard(json.dumps(bad))


def test_parse_storyboard_rejects_invalid_media_type():
    bad = json.loads(json.dumps(_VALID_SCENES))
    bad["scenes"][0]["media_type"] = "audio"
    with pytest.raises(ValueError, match="invalid media_type"):
        storyboard.parse_storyboard(json.dumps(bad))


def test_parse_storyboard_rejects_out_of_order_index():
    bad = json.loads(json.dumps(_VALID_SCENES))
    bad["scenes"][1]["index"] = 5
    with pytest.raises(ValueError, match="out-of-order index"):
        storyboard.parse_storyboard(json.dumps(bad))


def test_generate_storyboard_posts_script_and_parses_response(monkeypatch):
    captured = {}

    def fake_post(url, json, timeout):
        captured["url"] = url
        captured["input"] = json["input"]
        return SimpleNamespace(
            raise_for_status=lambda: None,
            json=lambda: {"output": __import__("json").dumps(_VALID_SCENES)},
        )

    monkeypatch.setattr(storyboard.requests, "post", fake_post)

    scenes = storyboard.generate_storyboard("http://127.0.0.1:8001", "final script text")

    assert captured["url"] == "http://127.0.0.1:8001/v1/agents/storyboard/run"
    assert captured["input"] == "final script text"
    assert len(scenes) == 2
```

Run: `pytest -q tests/test_content_pipeline_storyboard.py`
Expected: FAIL (module doesn't exist).

- [ ] **Step 2: Implement**

`scripts/content_pipeline/storyboard.py`:

```python
"""Storyboard stage: calls the storyboard agent and validates its raw
text output against the Scene contract before anything downstream
trusts it."""
from __future__ import annotations

import json

import requests

_TIMEOUT = 180
_REQUIRED_SCENE_KEYS = {"index", "narration_text", "visual_prompt", "media_type", "duration_hint_seconds"}
_VALID_MEDIA_TYPES = {"image", "video"}


def parse_storyboard(raw_output: str) -> list[dict]:
    try:
        data = json.loads(raw_output)
    except json.JSONDecodeError as exc:
        raise ValueError(
            f"storyboard agent did not return valid JSON: {exc}\nraw output: {raw_output[:500]}"
        ) from exc

    scenes = data.get("scenes") if isinstance(data, dict) else None
    if not isinstance(scenes, list) or not scenes:
        raise ValueError(f"storyboard JSON has no scenes list: {raw_output[:500]}")

    validated = []
    for expected_index, scene in enumerate(scenes):
        if not isinstance(scene, dict):
            raise ValueError(f"scene {expected_index} is not an object: {scene!r}")
        missing = _REQUIRED_SCENE_KEYS - scene.keys()
        if missing:
            raise ValueError(f"scene {expected_index} missing keys {missing}: {scene}")
        if scene["media_type"] not in _VALID_MEDIA_TYPES:
            raise ValueError(f"scene {expected_index} has invalid media_type: {scene['media_type']!r}")
        if scene["index"] != expected_index:
            raise ValueError(f"scene {expected_index} has out-of-order index {scene['index']}")
        validated.append(scene)
    return validated


def generate_storyboard(orchestrator_base_url: str, script_text: str) -> list[dict]:
    response = requests.post(
        f"{orchestrator_base_url}/v1/agents/storyboard/run",
        json={"input": script_text},
        timeout=_TIMEOUT,
    )
    response.raise_for_status()
    raw_output = response.json()["output"]
    return parse_storyboard(raw_output)
```

- [ ] **Step 3: Run tests to verify they pass**

Run: `pytest -q tests/test_content_pipeline_storyboard.py`
Expected: PASS (8 passed).

- [ ] **Step 4: Commit**

```bash
git add scripts/content_pipeline/storyboard.py tests/test_content_pipeline_storyboard.py
git commit -m "feat(content-pipeline): add storyboard stage with strict JSON validation"
```

---

### Task 7: Asset generation stage

**Files:**
- Create: `scripts/content_pipeline/assets.py`
- Create: `tests/test_content_pipeline_assets.py`

**Interfaces:**
- Calls `POST {orchestrator_base_url}/v1/generate` and
  `GET {orchestrator_base_url}/v1/jobs/{job_id}` (existing, this
  session's video work + pre-existing image work).
- Produces: `generate_scene_asset(orchestrator_base_url: str, scene: dict, *, image_workflow="sdxl_txt2img.json", video_preset="fast") -> tuple[str, str]`
  — returns `(job_id, host_path)`; `host_path` is the repo-root-relative
  path from the job's `result.host_paths[0]`, directly readable by
  Task 10's ffmpeg assembly since both run on the host.

- [ ] **Step 1: Write the failing test**

```python
"""Asset generation stage: submit a scene to the existing job queue and
poll it to a terminal state."""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from content_pipeline import assets  # noqa: E402


def _scene(media_type):
    return {"scene_index": 0, "media_type": media_type, "visual_prompt": "a red boat at sunset"}


def test_generate_scene_asset_submits_image_job_and_polls_to_done(monkeypatch):
    posted = {}

    def fake_post(url, json, timeout):
        posted["url"] = url
        posted["json"] = json
        return SimpleNamespace(raise_for_status=lambda: None, json=lambda: {"job_id": "job-1", "status": "queued"})

    poll_calls = []

    def fake_get(url, timeout):
        poll_calls.append(url)
        return SimpleNamespace(
            raise_for_status=lambda: None,
            json=lambda: {
                "job_id": "job-1", "status": "done",
                "result": {"host_paths": ["data/comfyui/ComfyUI/output/ComfyUI_00001_.png"]},
            },
        )

    monkeypatch.setattr(assets.requests, "post", fake_post)
    monkeypatch.setattr(assets.requests, "get", fake_get)
    monkeypatch.setattr(assets.time, "sleep", lambda _seconds: None)

    job_id, host_path = assets.generate_scene_asset("http://127.0.0.1:8001", _scene("image"))

    assert posted["url"] == "http://127.0.0.1:8001/v1/generate"
    assert posted["json"]["type"] == "image"
    assert posted["json"]["workflow"] == "sdxl_txt2img.json"
    assert "preset" not in posted["json"]
    assert job_id == "job-1"
    assert host_path == "data/comfyui/ComfyUI/output/ComfyUI_00001_.png"
    assert poll_calls == ["http://127.0.0.1:8001/v1/jobs/job-1"]


def test_generate_scene_asset_submits_video_job_with_preset(monkeypatch):
    posted = {}
    monkeypatch.setattr(
        assets.requests, "post",
        lambda url, json, timeout: (posted.update(json=json) or SimpleNamespace(
            raise_for_status=lambda: None, json=lambda: {"job_id": "job-2"},
        )),
    )
    monkeypatch.setattr(
        assets.requests, "get",
        lambda url, timeout: SimpleNamespace(
            raise_for_status=lambda: None,
            json=lambda: {"job_id": "job-2", "status": "done", "result": {"host_paths": ["data/video/verified/aios_video_job-2.mp4"]}},
        ),
    )

    job_id, host_path = assets.generate_scene_asset("http://127.0.0.1:8001", _scene("video"))

    assert posted["json"]["type"] == "video"
    assert posted["json"]["preset"] == "fast"
    assert "workflow" not in posted["json"]
    assert host_path == "data/video/verified/aios_video_job-2.mp4"


def test_generate_scene_asset_polls_until_terminal(monkeypatch):
    statuses = iter(["queued", "running", "done"])
    monkeypatch.setattr(
        assets.requests, "post",
        lambda url, json, timeout: SimpleNamespace(raise_for_status=lambda: None, json=lambda: {"job_id": "job-3"}),
    )
    monkeypatch.setattr(
        assets.requests, "get",
        lambda url, timeout: SimpleNamespace(
            raise_for_status=lambda: None,
            json=lambda: {"job_id": "job-3", "status": next(statuses), "result": {"host_paths": ["p.png"]}},
        ),
    )
    monkeypatch.setattr(assets.time, "sleep", lambda _seconds: None)

    _job_id, host_path = assets.generate_scene_asset("http://127.0.0.1:8001", _scene("image"))

    assert host_path == "p.png"


def test_generate_scene_asset_raises_on_job_error(monkeypatch):
    monkeypatch.setattr(
        assets.requests, "post",
        lambda url, json, timeout: SimpleNamespace(raise_for_status=lambda: None, json=lambda: {"job_id": "job-4"}),
    )
    monkeypatch.setattr(
        assets.requests, "get",
        lambda url, timeout: SimpleNamespace(
            raise_for_status=lambda: None,
            json=lambda: {"job_id": "job-4", "status": "error", "error": "ComfyUI node error", "result": None},
        ),
    )

    with pytest.raises(RuntimeError, match="ComfyUI node error"):
        assets.generate_scene_asset("http://127.0.0.1:8001", _scene("image"))


def test_generate_scene_asset_rejects_unknown_media_type():
    with pytest.raises(ValueError, match="unknown media_type"):
        assets.generate_scene_asset("http://127.0.0.1:8001", _scene("audio"))


def test_poll_job_raises_timeout_error(monkeypatch):
    monkeypatch.setattr(
        assets.requests, "get",
        lambda url, timeout: SimpleNamespace(raise_for_status=lambda: None, json=lambda: {"job_id": "job-5", "status": "running"}),
    )
    clock = iter([0.0, 0.0, 100.0])
    monkeypatch.setattr(assets.time, "monotonic", lambda: next(clock))
    monkeypatch.setattr(assets.time, "sleep", lambda _seconds: None)

    with pytest.raises(TimeoutError):
        assets.poll_job("http://127.0.0.1:8001", "job-5", poll_interval=0, timeout_seconds=10)
```

Run: `pytest -q tests/test_content_pipeline_assets.py`
Expected: FAIL (module doesn't exist).

- [ ] **Step 2: Implement**

`scripts/content_pipeline/assets.py`:

```python
"""Asset generation stage: submits a scene to the existing /v1/generate
job queue and polls /v1/jobs/{id} to a terminal state. No new GPU-facing
code — pure reuse of the image/video job system."""
from __future__ import annotations

import time

import requests

_SUBMIT_TIMEOUT = 10
_POLL_TIMEOUT = 10
_DEFAULT_POLL_INTERVAL = 5.0
_TERMINAL_STATUSES = {"done", "error", "cancelled"}


def submit_job(
    orchestrator_base_url: str,
    media_type: str,
    prompt: str,
    *,
    image_workflow: str | None = None,
    video_preset: str | None = None,
) -> str:
    payload: dict = {"type": media_type, "prompt": prompt}
    if media_type == "image" and image_workflow:
        payload["workflow"] = image_workflow
    if media_type == "video" and video_preset:
        payload["preset"] = video_preset
    response = requests.post(
        f"{orchestrator_base_url}/v1/generate", json=payload, timeout=_SUBMIT_TIMEOUT,
    )
    response.raise_for_status()
    return response.json()["job_id"]


def poll_job(
    orchestrator_base_url: str,
    job_id: str,
    *,
    poll_interval: float = _DEFAULT_POLL_INTERVAL,
    timeout_seconds: float = 3600,
) -> dict:
    deadline = time.monotonic() + timeout_seconds
    while True:
        response = requests.get(
            f"{orchestrator_base_url}/v1/jobs/{job_id}", timeout=_POLL_TIMEOUT,
        )
        response.raise_for_status()
        job = response.json()
        if job["status"] in _TERMINAL_STATUSES:
            return job
        if time.monotonic() >= deadline:
            raise TimeoutError(f"job {job_id} did not finish within {timeout_seconds}s")
        time.sleep(poll_interval)


def generate_scene_asset(
    orchestrator_base_url: str,
    scene: dict,
    *,
    image_workflow: str = "sdxl_txt2img.json",
    video_preset: str = "fast",
) -> tuple[str, str]:
    media_type = scene["media_type"]
    if media_type not in ("image", "video"):
        raise ValueError(f"unknown media_type: {media_type!r}")

    job_id = submit_job(
        orchestrator_base_url, media_type, scene["visual_prompt"],
        image_workflow=image_workflow, video_preset=video_preset,
    )
    timeout = 600 if media_type == "image" else (1800 if video_preset == "fast" else 3600)
    job = poll_job(orchestrator_base_url, job_id, timeout_seconds=timeout)

    if job["status"] != "done":
        raise RuntimeError(
            f"scene asset generation failed: job {job_id} status={job['status']} "
            f"error={job.get('error')}"
        )
    host_paths = (job.get("result") or {}).get("host_paths") or []
    if not host_paths:
        raise RuntimeError(f"scene asset generation returned no host_paths: job {job_id}")
    return job_id, host_paths[0]
```

- [ ] **Step 3: Run tests to verify they pass**

Run: `pytest -q tests/test_content_pipeline_assets.py`
Expected: PASS (6 passed).

- [ ] **Step 4: Commit**

```bash
git add scripts/content_pipeline/assets.py tests/test_content_pipeline_assets.py
git commit -m "feat(content-pipeline): add asset generation stage"
```

---

### Task 8: Narration stage

**Files:**
- Create: `scripts/content_pipeline/narration.py`
- Create: `tests/test_content_pipeline_narration.py`

**Interfaces:**
- Calls `POST {tts_base_url}/v1/audio/speech` (existing Kokoro TTS
  service) and shells out to `ffprobe`.
- Produces: `synthesize_scene_audio(tts_base_url: str, text: str, output_path: Path, *, voice="af_bella") -> float`
  (writes the WAV, returns its real duration in seconds — the
  authoritative value Task 10 uses, never the storyboard's
  `duration_hint_seconds`); `probe_duration_seconds(path: Path) -> float`.

- [ ] **Step 1: Write the failing test**

```python
"""Narration stage: synthesize per-scene audio via Kokoro TTS and
measure its real duration."""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from content_pipeline import narration  # noqa: E402


def test_probe_duration_seconds_parses_ffprobe_output(monkeypatch):
    def fake_run(cmd, capture_output, text, check):
        assert cmd[0] == "ffprobe"
        return SimpleNamespace(stdout='{"format": {"duration": "3.375000"}}', returncode=0)

    monkeypatch.setattr(narration.subprocess, "run", fake_run)

    duration = narration.probe_duration_seconds(Path("/tmp/clip.wav"))

    assert duration == pytest.approx(3.375)


def test_synthesize_scene_audio_writes_file_and_returns_duration(tmp_path, monkeypatch):
    captured = {}

    def fake_post(url, json, timeout):
        captured["url"] = url
        captured["json"] = json
        return SimpleNamespace(raise_for_status=lambda: None, content=b"RIFF....WAVEfmt ")

    monkeypatch.setattr(narration.requests, "post", fake_post)
    monkeypatch.setattr(narration, "probe_duration_seconds", lambda path: 4.2)

    output_path = tmp_path / "scene_000_narration.wav"
    duration = narration.synthesize_scene_audio("http://127.0.0.1:8004", "Hello world.", output_path)

    assert captured["url"] == "http://127.0.0.1:8004/v1/audio/speech"
    assert captured["json"] == {"input": "Hello world.", "voice": "af_bella"}
    assert output_path.read_bytes() == b"RIFF....WAVEfmt "
    assert duration == 4.2


def test_synthesize_scene_audio_honors_custom_voice(tmp_path, monkeypatch):
    captured = {}
    monkeypatch.setattr(
        narration.requests, "post",
        lambda url, json, timeout: (captured.update(json=json) or SimpleNamespace(
            raise_for_status=lambda: None, content=b"x",
        )),
    )
    monkeypatch.setattr(narration, "probe_duration_seconds", lambda path: 1.0)

    narration.synthesize_scene_audio(
        "http://127.0.0.1:8004", "Hi.", tmp_path / "a.wav", voice="am_michael",
    )

    assert captured["json"]["voice"] == "am_michael"
```

Run: `pytest -q tests/test_content_pipeline_narration.py`
Expected: FAIL (module doesn't exist).

- [ ] **Step 2: Implement**

`scripts/content_pipeline/narration.py`:

```python
"""Narration stage: synthesizes per-scene audio via the existing Kokoro
TTS service and measures its real duration — the authoritative length
used for assembly, never the storyboard's duration_hint_seconds."""
from __future__ import annotations

import json
import subprocess
from pathlib import Path

import requests

_TTS_TIMEOUT = 60


def probe_duration_seconds(path: Path) -> float:
    result = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "json", str(path)],
        capture_output=True, text=True, check=True,
    )
    data = json.loads(result.stdout)
    return float(data["format"]["duration"])


def synthesize_scene_audio(
    tts_base_url: str,
    text: str,
    output_path: Path,
    *,
    voice: str = "af_bella",
) -> float:
    response = requests.post(
        f"{tts_base_url}/v1/audio/speech",
        json={"input": text, "voice": voice},
        timeout=_TTS_TIMEOUT,
    )
    response.raise_for_status()
    Path(output_path).write_bytes(response.content)
    return probe_duration_seconds(output_path)
```

- [ ] **Step 3: Run tests to verify they pass**

Run: `pytest -q tests/test_content_pipeline_narration.py`
Expected: PASS (3 passed).

- [ ] **Step 4: Commit**

```bash
git add scripts/content_pipeline/narration.py tests/test_content_pipeline_narration.py
git commit -m "feat(content-pipeline): add narration stage"
```

---

### Task 9: Subtitles stage

**Files:**
- Create: `scripts/content_pipeline/subtitles.py`
- Create: `tests/test_content_pipeline_subtitles.py`

**Interfaces:**
- Consumes: Task 1's `verbose_json` STT response format.
- Produces: `transcribe_scene(stt_base_url: str, audio_path: Path) -> list[dict]`
  (each dict: `{"start": float, "end": float, "text": str}`, scene-relative
  seconds); `build_srt(scenes_with_segments: list[tuple[float, list[dict]]]) -> str`
  — `scenes_with_segments` pairs each scene's cumulative timeline offset
  with its segments, used by Task 10.

- [ ] **Step 1: Write the failing test**

```python
"""Subtitles stage: transcribe narration audio and build a run-level SRT
with correct absolute offsets."""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from content_pipeline import subtitles  # noqa: E402


def test_transcribe_scene_requests_verbose_json_and_returns_segments(tmp_path, monkeypatch):
    audio = tmp_path / "scene_000.wav"
    audio.write_bytes(b"fake-wav")
    captured = {}

    def fake_post(url, files, data, timeout):
        captured["url"] = url
        captured["data"] = data
        captured["filename"] = files["file"][0]
        return SimpleNamespace(
            raise_for_status=lambda: None,
            json=lambda: {"segments": [{"start": 0.0, "end": 1.2, "text": "Hello."}]},
        )

    monkeypatch.setattr(subtitles.requests, "post", fake_post)

    segments = subtitles.transcribe_scene("http://127.0.0.1:8003", audio)

    assert captured["url"] == "http://127.0.0.1:8003/v1/audio/transcriptions"
    assert captured["data"] == {"response_format": "verbose_json"}
    assert captured["filename"] == "scene_000.wav"
    assert segments == [{"start": 0.0, "end": 1.2, "text": "Hello."}]


def test_format_srt_timestamp():
    assert subtitles._format_srt_timestamp(0.0) == "00:00:00,000"
    assert subtitles._format_srt_timestamp(1.5) == "00:00:01,500"
    assert subtitles._format_srt_timestamp(65.125) == "00:01:05,125"
    assert subtitles._format_srt_timestamp(3661.001) == "01:01:01,001"


def test_build_srt_applies_cumulative_offsets_and_sequential_index():
    scenes_with_segments = [
        (0.0, [{"start": 0.0, "end": 1.0, "text": "Scene one line one."}]),
        (5.0, [
            {"start": 0.0, "end": 0.8, "text": "Scene two line one."},
            {"start": 0.8, "end": 2.0, "text": "Scene two line two."},
        ]),
    ]

    srt = subtitles.build_srt(scenes_with_segments)

    assert srt == (
        "1\n00:00:00,000 --> 00:00:01,000\nScene one line one.\n\n"
        "2\n00:00:05,000 --> 00:00:05,800\nScene two line one.\n\n"
        "3\n00:00:05,800 --> 00:00:07,000\nScene two line two.\n"
    )


def test_build_srt_empty_scenes_produces_empty_string():
    assert subtitles.build_srt([]) == ""
```

Run: `pytest -q tests/test_content_pipeline_subtitles.py`
Expected: FAIL (module doesn't exist).

- [ ] **Step 2: Implement**

`scripts/content_pipeline/subtitles.py`:

```python
"""Subtitles stage: transcribes each scene's narration audio (via the
existing STT service's verbose_json format, Task 1) and builds one
run-level SRT with correct absolute offsets across scenes."""
from __future__ import annotations

from pathlib import Path

import requests

_STT_TIMEOUT = 60


def transcribe_scene(stt_base_url: str, audio_path: Path) -> list[dict]:
    with open(audio_path, "rb") as handle:
        response = requests.post(
            f"{stt_base_url}/v1/audio/transcriptions",
            files={"file": (Path(audio_path).name, handle, "audio/wav")},
            data={"response_format": "verbose_json"},
            timeout=_STT_TIMEOUT,
        )
    response.raise_for_status()
    return response.json()["segments"]


def _format_srt_timestamp(seconds: float) -> str:
    millis_total = round(seconds * 1000)
    hours, millis_total = divmod(millis_total, 3_600_000)
    minutes, millis_total = divmod(millis_total, 60_000)
    secs, millis = divmod(millis_total, 1000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d},{millis:03d}"


def build_srt(scenes_with_segments: list[tuple[float, list[dict]]]) -> str:
    """`scenes_with_segments`: [(scene_offset_seconds, segments), ...] in
    scene order. Segment start/end are scene-relative; this adds each
    scene's cumulative offset to produce one continuous timeline."""
    blocks = []
    index = 1
    for offset, segments in scenes_with_segments:
        for segment in segments:
            start = offset + segment["start"]
            end = offset + segment["end"]
            blocks.append(
                f"{index}\n{_format_srt_timestamp(start)} --> {_format_srt_timestamp(end)}\n"
                f"{segment['text'].strip()}\n"
            )
            index += 1
    return "\n".join(blocks)
```

- [ ] **Step 3: Run tests to verify they pass**

Run: `pytest -q tests/test_content_pipeline_subtitles.py`
Expected: PASS (4 passed).

- [ ] **Step 4: Commit**

```bash
git add scripts/content_pipeline/subtitles.py tests/test_content_pipeline_subtitles.py
git commit -m "feat(content-pipeline): add subtitles stage"
```

---

### Task 10: Assembly stage

**Files:**
- Create: `scripts/content_pipeline/assembly.py`
- Create: `tests/test_content_pipeline_assembly.py`

**Interfaces:**
- Consumes: `subtitles.build_srt` (Task 9).
- Produces: `assemble_video(scenes: list[dict], work_dir: Path, output_path: Path) -> Path`.
  Each `scene` dict must have `asset_path`, `audio_path`,
  `duration_seconds`, `media_type`, `segments` (Task 10's caller, Task 11,
  assembles this shape from the DB + Task 9's transcription output).

- [ ] **Step 1: Write the failing test**

All ffmpeg/ffprobe calls are faked via a captured-command list — no real
subprocess execution, matching the design's testing constraint.

```python
"""Assembly stage: fit each scene's visual to its narration duration,
concat, mux audio, burn subtitles — all via faked subprocess calls."""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from content_pipeline import assembly  # noqa: E402


@pytest.fixture
def fake_run(monkeypatch):
    calls = []

    def _fake(cmd, capture_output, text):
        calls.append(cmd)
        # Assembly writes real files at each step's declared output path
        # so later steps (e.g. reading the SRT) can proceed; ffmpeg's
        # own output-writing is exactly what's being faked here.
        return SimpleNamespace(returncode=0, stderr="")

    monkeypatch.setattr(assembly.subprocess, "run", _fake)
    return calls


def test_render_scene_visual_video_uses_stream_loop_and_scale_pad(fake_run, tmp_path):
    out = tmp_path / "scene_000.mp4"

    assembly.render_scene_visual("/src/clip.mp4", 8.0, out, is_video=True)

    cmd = fake_run[0]
    assert cmd[0] == "ffmpeg"
    assert "-stream_loop" in cmd
    assert "-t" in cmd and cmd[cmd.index("-t") + 1] == "8.000"
    assert "-an" in cmd
    assert any("scale=1280:720" in part for part in cmd)


def test_render_scene_visual_image_uses_loop_and_scale_pad(fake_run, tmp_path):
    out = tmp_path / "scene_001.mp4"

    assembly.render_scene_visual("/src/title.png", 3.0, out, is_video=False)

    cmd = fake_run[0]
    assert "-loop" in cmd and cmd[cmd.index("-loop") + 1] == "1"
    assert "-t" in cmd and cmd[cmd.index("-t") + 1] == "3.000"
    assert any("scale=1280:720" in part for part in cmd)


def test_run_raises_with_stderr_on_nonzero_exit(monkeypatch, tmp_path):
    monkeypatch.setattr(
        assembly.subprocess, "run",
        lambda cmd, capture_output, text: SimpleNamespace(returncode=1, stderr="boom"),
    )

    with pytest.raises(RuntimeError, match="boom"):
        assembly.render_scene_visual("/src/x.mp4", 1.0, tmp_path / "o.mp4", is_video=True)


def test_assemble_video_runs_all_steps_in_order(fake_run, tmp_path, monkeypatch):
    monkeypatch.setattr(assembly, "_sha256_of", lambda path: "deadbeef")
    scenes = [
        {
            "asset_path": "/src/scene0.mp4", "audio_path": str(tmp_path / "a0.wav"),
            "duration_seconds": 5.0, "media_type": "video",
            "segments": [{"start": 0.0, "end": 1.0, "text": "Hi."}],
        },
        {
            "asset_path": "/src/scene1.png", "audio_path": str(tmp_path / "a1.wav"),
            "duration_seconds": 3.0, "media_type": "image",
            "segments": [{"start": 0.0, "end": 1.0, "text": "Bye."}],
        },
    ]
    work_dir = tmp_path / "work"
    output_path = tmp_path / "final.mp4"

    assembly.assemble_video(scenes, work_dir, output_path)

    # 2 scene renders + concat visuals + concat audio + mux + burn subtitles
    assert len(fake_run) == 6
    assert fake_run[0][0] == "ffmpeg"  # scene 0 render
    assert fake_run[1][0] == "ffmpeg"  # scene 1 render
    assert "concat" in fake_run[2]     # visual concat
    assert "concat" in fake_run[3]     # audio concat
    assert fake_run[4][fake_run[4].index("-i") + 1].endswith("silent.mp4")  # mux
    assert any("subtitles=" in part for part in fake_run[5])  # burn subtitles

    srt_path = work_dir / "captions.srt"
    assert srt_path.exists()
    assert "Hi." in srt_path.read_text()
    assert "Bye." in srt_path.read_text()
    # scene 1's segment offset must be scene 0's duration (5.0s)
    assert "00:00:05,000" in srt_path.read_text()
```

Run: `pytest -q tests/test_content_pipeline_assembly.py`
Expected: FAIL (module doesn't exist).

- [ ] **Step 2: Implement**

`scripts/content_pipeline/assembly.py`:

```python
"""Assembly stage: fits each scene's visual to its real narration
duration, concats scenes, mux narration audio, burns subtitles — all via
ffmpeg/ffprobe on the host."""
from __future__ import annotations

import hashlib
import subprocess
from pathlib import Path

from .subtitles import build_srt

TARGET_WIDTH = 1280
TARGET_HEIGHT = 720
_SCALE_PAD = (
    f"scale={TARGET_WIDTH}:{TARGET_HEIGHT}:force_original_aspect_ratio=decrease,"
    f"pad={TARGET_WIDTH}:{TARGET_HEIGHT}:(ow-iw)/2:(oh-ih)/2,setsar=1"
)


def _run(cmd: list[str]) -> None:
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(f"command failed: {' '.join(cmd)}\n{result.stderr[-2000:]}")


def _sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def render_scene_visual(source_path, duration_seconds: float, output_path, *, is_video: bool) -> None:
    if is_video:
        cmd = [
            "ffmpeg", "-y", "-stream_loop", "-1", "-i", str(source_path),
            "-t", f"{duration_seconds:.3f}",
            "-vf", _SCALE_PAD, "-an",
            "-c:v", "libx264", "-pix_fmt", "yuv420p",
            str(output_path),
        ]
    else:
        cmd = [
            "ffmpeg", "-y", "-loop", "1", "-i", str(source_path),
            "-t", f"{duration_seconds:.3f}",
            "-vf", _SCALE_PAD,
            "-c:v", "libx264", "-pix_fmt", "yuv420p",
            str(output_path),
        ]
    _run(cmd)


def _concat(paths: list, output_path: Path, work_dir: Path, list_name: str) -> None:
    filelist = Path(work_dir) / list_name
    filelist.write_text("".join(f"file '{Path(p).resolve()}'\n" for p in paths))
    _run(["ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", str(filelist), "-c", "copy", str(output_path)])


def mux_audio(video_path, audio_path, output_path) -> None:
    _run([
        "ffmpeg", "-y", "-i", str(video_path), "-i", str(audio_path),
        "-c:v", "copy", "-c:a", "aac", "-shortest", str(output_path),
    ])


def burn_subtitles(video_path, srt_path, output_path) -> None:
    _run([
        "ffmpeg", "-y", "-i", str(video_path),
        "-vf", f"subtitles={srt_path}",
        "-c:a", "copy", str(output_path),
    ])


def assemble_video(scenes: list[dict], work_dir, output_path) -> Path:
    """`scenes`: ordered list of dicts with asset_path, audio_path,
    duration_seconds, media_type, segments (scene-relative STT segments).
    Writes the final assembled+subtitled .mp4 to `output_path`."""
    work_dir = Path(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)

    visual_clips = []
    for index, scene in enumerate(scenes):
        clip_path = work_dir / f"scene_{index:03d}.mp4"
        render_scene_visual(
            scene["asset_path"], scene["duration_seconds"], clip_path,
            is_video=(scene["media_type"] == "video"),
        )
        visual_clips.append(clip_path)

    silent_video = work_dir / "silent.mp4"
    _concat(visual_clips, silent_video, work_dir, "concat_visuals.txt")

    narration_track = work_dir / "narration.wav"
    _concat([s["audio_path"] for s in scenes], narration_track, work_dir, "concat_audio.txt")

    muxed = work_dir / "muxed.mp4"
    mux_audio(silent_video, narration_track, muxed)

    offset = 0.0
    scenes_with_segments = []
    for scene in scenes:
        scenes_with_segments.append((offset, scene["segments"]))
        offset += scene["duration_seconds"]
    srt_path = work_dir / "captions.srt"
    srt_path.write_text(build_srt(scenes_with_segments))

    burn_subtitles(muxed, srt_path, output_path)
    return Path(output_path)
```

- [ ] **Step 3: Run tests to verify they pass**

Run: `pytest -q tests/test_content_pipeline_assembly.py`
Expected: PASS (4 passed).

- [ ] **Step 4: Commit**

```bash
git add scripts/content_pipeline/assembly.py tests/test_content_pipeline_assembly.py
git commit -m "feat(content-pipeline): add assembly stage"
```

---

### Task 11: CLI driver

**Files:**
- Create: `scripts/run-content-pipeline`
- Create: `tests/test_run_content_pipeline.py`

**Interfaces:**
- Consumes every module from Tasks 3-10.
- Produces: `main(argv=None) -> int`, importable by the test file as
  `scripts/run-content-pipeline`'s module (loaded via `importlib`, since
  it has no `.py` suffix, matching how `services/stt/app.py` was loaded
  in Task 1).

- [ ] **Step 1: Write the failing test**

Every stage function is monkeypatched; this test exercises only the
driver's sequencing/resume logic, not the stages themselves (each stage
already has its own tests).

```python
"""CLI driver: sequences all stages, and correctly skips already-completed
stages/scenes when resuming."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from content_pipeline import db  # noqa: E402


@pytest.fixture
def driver(monkeypatch, tmp_path):
    monkeypatch.setenv("CONTENT_PIPELINE_DB", str(tmp_path / "pipeline.sqlite"))
    spec = importlib.util.spec_from_file_location(
        "aios_test_run_content_pipeline", ROOT / "scripts" / "run-content-pipeline"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setattr(module, "OUTPUT_DIR", tmp_path / "output")
    monkeypatch.setattr(module, "WORK_DIR_ROOT", tmp_path / "work")
    return module


def _stub_all_stages(monkeypatch, driver_module, *, scenes=None):
    scenes = scenes or [
        {"index": 0, "narration_text": "Hi.", "visual_prompt": "a boat", "media_type": "video", "duration_hint_seconds": 5.0},
    ]
    monkeypatch.setattr(driver_module.research, "gather_sources", lambda base, conn, run_id: ["source text"])
    monkeypatch.setattr(driver_module.script_stages, "run_script_chain", lambda base, conn, run_id, topic, texts: "polished script")
    monkeypatch.setattr(driver_module.storyboard, "generate_storyboard", lambda base, script: scenes)
    monkeypatch.setattr(
        driver_module.assets, "generate_scene_asset",
        lambda base, scene: ("job-1", "data/comfyui/ComfyUI/output/x.png"),
    )
    monkeypatch.setattr(
        driver_module.narration, "synthesize_scene_audio",
        lambda base, text, path, **kw: (Path(path).write_bytes(b"wav"), 4.0)[1],
    )
    monkeypatch.setattr(
        driver_module.subtitles, "transcribe_scene",
        lambda base, path: [{"start": 0.0, "end": 1.0, "text": "Hi."}],
    )
    monkeypatch.setattr(
        driver_module.assembly, "assemble_video",
        lambda scenes, work_dir, output_path: (Path(output_path).write_bytes(b"final-mp4"), Path(output_path))[1],
    )


def test_full_run_reaches_done(monkeypatch, driver):
    _stub_all_stages(monkeypatch, driver)

    exit_code = driver.main(["--topic", "Pi-hole 6 Released", "--source", "https://example.com/a"])

    assert exit_code == 0
    conn = db.connect()
    runs = conn.execute("SELECT id, status FROM runs").fetchall()
    assert len(runs) == 1
    assert runs[0]["status"] == "done"
    output = db.get_final_output(conn, runs[0]["id"])
    assert output is not None
    assert Path(output["video_path"]).exists()


def test_resume_skips_already_completed_stages(monkeypatch, driver):
    _stub_all_stages(monkeypatch, driver)
    conn = db.connect()
    run_id = "existing-run"
    db.create_run(conn, run_id, "Topic", "tech-ai-news")
    db.add_source(conn, run_id, 0, "https://example.com/a")
    db.save_source_cleaned_text(conn, run_id, 0, "already cleaned")
    db.save_script_stage(conn, run_id, "polish", "already polished")
    db.update_run_status(conn, run_id, "storyboarding")

    def fail(*a, **kw):
        raise AssertionError("should not re-run a completed stage")

    monkeypatch.setattr(driver.research, "gather_sources", fail)
    monkeypatch.setattr(driver.script_stages, "run_script_chain", fail)

    exit_code = driver.main(["--resume", run_id])

    assert exit_code == 0
    assert db.get_run(conn, run_id)["status"] == "done"


def test_missing_topic_and_resume_is_an_argument_error(driver, capsys):
    with pytest.raises(SystemExit) as exc_info:
        driver.main([])
    assert exc_info.value.code == 2


def test_resume_unknown_run_id_exits_with_error(driver, capsys):
    exit_code = driver.main(["--resume", "no-such-run"])

    assert exit_code == 1
    assert "no such run" in capsys.readouterr().err


def test_stage_failure_marks_run_error_and_prints_resume_hint(monkeypatch, driver, capsys):
    _stub_all_stages(monkeypatch, driver)
    monkeypatch.setattr(
        driver.storyboard, "generate_storyboard",
        lambda base, script: (_ for _ in ()).throw(ValueError("bad storyboard JSON")),
    )

    exit_code = driver.main(["--topic", "Topic", "--source", "notes"])

    assert exit_code == 1
    stderr = capsys.readouterr().err
    assert "bad storyboard JSON" in stderr
    assert "--resume" in stderr
    conn = db.connect()
    row = conn.execute("SELECT status FROM runs").fetchone()
    assert row["status"] == "error"
```

Run: `pytest -q tests/test_run_content_pipeline.py`
Expected: FAIL (`scripts/run-content-pipeline` doesn't exist).

- [ ] **Step 2: Implement**

`scripts/run-content-pipeline` (create executable, no `.py` suffix,
matching `scripts/provision-video-models`/`scripts/init-c2pa`):

```python
#!/usr/bin/env python3
"""CLI driver for the content pipeline first slice.

Runs topic + sources -> researched sources -> 3-stage script -> storyboard
-> per-scene assets/voice/subtitles -> assembled final .mp4. Safe to
re-run with --resume RUN_ID after a crash or interruption; each stage (and
each scene within the generating stage) is skipped if its output already
exists in data/content/pipeline.sqlite.

Talks to the orchestrator and TTS/STT services only over HTTP — see
docs/superpowers/specs/2026-08-04-content-pipeline-first-slice-design.md
for why (the seam for a later services/content-pipeline/ extraction).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import uuid
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from content_pipeline import assembly, assets, db, narration, research, script_stages, storyboard, subtitles  # noqa: E402

ORCHESTRATOR_BASE = os.getenv("ORCHESTRATOR_BASE_URL", "http://127.0.0.1:8001")
TTS_BASE = os.getenv("CONTENT_PIPELINE_TTS_BASE", "http://127.0.0.1:8004")
STT_BASE = os.getenv("CONTENT_PIPELINE_STT_BASE", "http://127.0.0.1:8003")
OUTPUT_DIR = REPO_ROOT / "data" / "content" / "output"
WORK_DIR_ROOT = REPO_ROOT / "data" / "content" / "work"


def _parse_args(argv):
    parser = argparse.ArgumentParser(description="Run the content pipeline first slice.")
    parser.add_argument("--topic", help="Video topic (required unless --resume)")
    parser.add_argument(
        "--source", action="append", default=[],
        help="A source URL or literal text; repeatable, 1-3 recommended",
    )
    parser.add_argument("--niche", default="tech-ai-news")
    parser.add_argument("--resume", metavar="RUN_ID", help="Resume an existing run by ID")
    args = parser.parse_args(argv)
    if not args.resume and not args.topic:
        parser.error("--topic is required unless --resume is given")
    return args


def _start_or_load_run(conn, args) -> str:
    if args.resume:
        run = db.get_run(conn, args.resume)
        if run is None:
            print(f"no such run: {args.resume}", file=sys.stderr)
            sys.exit(1)
        return args.resume

    run_id = str(uuid.uuid4())
    db.create_run(conn, run_id, args.topic, args.niche)
    for index, source in enumerate(args.source):
        db.add_source(conn, run_id, index, source)
    return run_id


def _run_research_stage(conn, run_id):
    run = db.get_run(conn, run_id)
    if run["status"] != "researching":
        return [s["cleaned_text"] for s in db.get_sources(conn, run_id)]
    source_texts = research.gather_sources(ORCHESTRATOR_BASE, conn, run_id)
    db.update_run_status(conn, run_id, "scripting")
    return source_texts


def _run_script_stage(conn, run_id, topic, source_texts):
    run = db.get_run(conn, run_id)
    if run["status"] != "scripting":
        return db.get_script_stage(conn, run_id, "polish")
    polished = script_stages.run_script_chain(ORCHESTRATOR_BASE, conn, run_id, topic, source_texts)
    db.update_run_status(conn, run_id, "storyboarding")
    return polished


def _run_storyboard_stage(conn, run_id, script_text) -> None:
    run = db.get_run(conn, run_id)
    if run["status"] != "storyboarding":
        return
    scenes = storyboard.generate_storyboard(ORCHESTRATOR_BASE, script_text)
    db.save_scenes(conn, run_id, scenes)
    db.update_run_status(conn, run_id, "generating")


def _generate_one_scene(conn, run_id, scene, work_dir) -> None:
    idx = scene["scene_index"]

    if scene["status"] == "pending":
        job_id, asset_path = assets.generate_scene_asset(ORCHESTRATOR_BASE, scene)
        db.update_scene(conn, run_id, idx, job_id=job_id, asset_path=asset_path, status="generated")
        scene = db.get_scenes(conn, run_id)[idx]

    if scene["status"] == "generated":
        audio_path = work_dir / f"scene_{idx:03d}_narration.wav"
        duration = narration.synthesize_scene_audio(TTS_BASE, scene["narration_text"], audio_path)
        db.update_scene(conn, run_id, idx, audio_path=str(audio_path), duration_seconds=duration, status="voiced")
        scene = db.get_scenes(conn, run_id)[idx]

    if scene["status"] == "voiced":
        segments = subtitles.transcribe_scene(STT_BASE, scene["audio_path"])
        subtitle_path = work_dir / f"scene_{idx:03d}_segments.json"
        subtitle_path.write_text(json.dumps(segments))
        db.update_scene(conn, run_id, idx, subtitle_path=str(subtitle_path), status="ready")


def _run_generating_stage(conn, run_id, work_dir) -> None:
    run = db.get_run(conn, run_id)
    if run["status"] != "generating":
        return
    for scene in db.get_scenes(conn, run_id):
        _generate_one_scene(conn, run_id, scene, work_dir)
    db.update_run_status(conn, run_id, "assembling")


def _run_assembling_stage(conn, run_id, work_dir) -> Path:
    run = db.get_run(conn, run_id)
    if run["status"] == "done":
        return Path(db.get_final_output(conn, run_id)["video_path"])

    scenes = db.get_scenes(conn, run_id)
    for scene in scenes:
        scene["segments"] = json.loads(Path(scene["subtitle_path"]).read_text())

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    output_path = OUTPUT_DIR / f"{run_id}.mp4"
    assembly.assemble_video(scenes, work_dir, output_path)

    sha256 = hashlib.sha256(output_path.read_bytes()).hexdigest()
    db.save_final_output(conn, run_id, str(output_path), sha256)
    db.update_run_status(conn, run_id, "done")
    return output_path


def main(argv=None) -> int:
    args = _parse_args(argv if argv is not None else sys.argv[1:])
    conn = db.connect()
    run_id = _start_or_load_run(conn, args)
    run = db.get_run(conn, run_id)
    print(f"run {run_id} — topic: {run['topic']!r} — status: {run['status']}")

    work_dir = WORK_DIR_ROOT / run_id
    work_dir.mkdir(parents=True, exist_ok=True)

    try:
        source_texts = _run_research_stage(conn, run_id)
        polished = _run_script_stage(conn, run_id, run["topic"], source_texts)
        _run_storyboard_stage(conn, run_id, polished)
        _run_generating_stage(conn, run_id, work_dir)
        output_path = _run_assembling_stage(conn, run_id, work_dir)
    except Exception as exc:
        db.update_run_status(conn, run_id, "error")
        print(f"run {run_id} failed: {exc}", file=sys.stderr)
        print(f"resume with: scripts/run-content-pipeline --resume {run_id}", file=sys.stderr)
        return 1

    print(f"done: {output_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
```

Make it executable:

```bash
chmod 755 scripts/run-content-pipeline
```

- [ ] **Step 3: Run tests to verify they pass**

Run: `pytest -q tests/test_run_content_pipeline.py`
Expected: PASS (5 passed).

- [ ] **Step 4: Run the full new-code suite together**

Run: `pytest -q tests/test_stt_verbose_json.py tests/test_content_pipeline_agents.py tests/test_content_pipeline_db.py tests/test_content_pipeline_research.py tests/test_content_pipeline_script_stages.py tests/test_content_pipeline_storyboard.py tests/test_content_pipeline_assets.py tests/test_content_pipeline_narration.py tests/test_content_pipeline_subtitles.py tests/test_content_pipeline_assembly.py tests/test_run_content_pipeline.py`
Expected: PASS, all green together (catches any cross-test state leakage
through the shared `CONTENT_PIPELINE_DB` env var default).

- [ ] **Step 5: Commit**

```bash
git add scripts/run-content-pipeline tests/test_run_content_pipeline.py
git commit -m "feat(content-pipeline): add CLI driver with resumable stage sequencing"
```

---

### Task 12: Docs and full-suite verification

**Files:**
- Modify: `docs/GETTING_STARTED.md`

- [ ] **Step 1: Document the CLI**

Add a new subsection after the existing §5.5 Video generation section
(renumber subsequent §5.x headings by +1, matching how §5.5 itself was
inserted earlier):

```markdown
### 5.6 Content pipeline (topic + sources -> assembled video)

First-slice proof of concept: manual topic input only (no automated
discovery), tech/AI news niche, Kokoro narration, no music, no upload —
see `docs/superpowers/specs/2026-08-04-content-pipeline-first-slice-design.md`
for the full design and what's deliberately out of scope.

Requires `./ai-stack core` (orchestrator, LiteLLM) plus `./ai-stack video`
(ComfyUI + job worker, for scene visuals) and `./ai-stack voice` (Kokoro
TTS + Whisper STT, for narration and subtitles) all running.

```bash
scripts/run-content-pipeline \
  --topic "Pi-hole 6 Released" \
  --source "https://example.com/pihole-6-release-notes" \
  --source "pasted notes about what changed"
```

Prints a `run <id>` line, then each stage as it completes. A long-form
video generates ~15-30 scenes, each needing a real GPU generation job —
expect several hours for a full run (see the design spec's GPU-time
discussion). If it's interrupted or fails partway, resume with:

```bash
scripts/run-content-pipeline --resume <run-id>
```

Output lands at `data/content/output/<run-id>.mp4`; pipeline state is
inspectable directly in `data/content/pipeline.sqlite`.
```

- [ ] **Step 2: Run the complete non-destructive suite**

Run:

```bash
pytest -q tests/
python3 -m py_compile \
  services/stt/app.py \
  orchestrator/agents/script_outline.py orchestrator/agents/script_expand.py \
  orchestrator/agents/script_polish.py orchestrator/agents/storyboard.py \
  orchestrator/agents/__init__.py \
  scripts/content_pipeline/db.py scripts/content_pipeline/research.py \
  scripts/content_pipeline/script_stages.py scripts/content_pipeline/storyboard.py \
  scripts/content_pipeline/assets.py scripts/content_pipeline/narration.py \
  scripts/content_pipeline/subtitles.py scripts/content_pipeline/assembly.py
python3 -m py_compile scripts/run-content-pipeline
bash -n scripts/run-content-pipeline 2>/dev/null; echo "(expected to fail — it's Python, not bash; py_compile above is the real check)"
git diff --check
git status --short
```

Expected: `pytest` reports the full suite passing including every new
test file; all `py_compile` invocations succeed; `git diff --check`
reports no whitespace errors.

#### Milestone review

Show the complete Task 1-12 diff and the verification output above. Wait
for the user to review the changed files before staging/committing
anything (per this repo's CLAUDE.md — never stage on the user's behalf).

Suggested commit message for the docs commit:

```
docs(content-pipeline): document the CLI driver and runtime expectations
```

Do not stage or commit on the user's behalf.
