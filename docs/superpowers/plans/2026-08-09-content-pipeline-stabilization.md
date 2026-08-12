# Content Pipeline Stabilization Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Stabilize the existing topic-to-video first slice, keep all runtime artifacts local, lock the side-work fixes behind regression tests, and prepare a separately approved 2-3-scene runtime proof.

**Architecture:** Preserve the host-driven HTTP pipeline and exclusive GPU controller. Remove the automatic NAS/export/delete path, add a new-run-only `--max-scenes` smoke limit, and validate the already-landed Hermes/GPU/image-result fixes with focused tests before a local-only runtime checkpoint.

**Tech Stack:** Python 3.10, FastAPI, pydantic-ai, pytest, SQLite, Docker Compose, ComfyUI, Kokoro, faster-whisper, ffmpeg/ffprobe, Git.

**Approved design:** `docs/superpowers/specs/2026-08-09-content-pipeline-stabilization-design.md`

## Global Constraints

- Work only on branch `stabilize/content-pipeline`; preserve `main` and existing history.
- Commit `7566f59` already contains the approved design plus the eleven runtime side-work edits and accidental executable-bit changes. Do not amend, reset, rebase, or otherwise rewrite it; repair forward.
- Never stage with Windows Git against the WSL checkout. Run every Git command through WSL Git from `/home/workbench/ai-os`.
- Never use `git add -A` or `git add .`; stage only the exact reviewed paths listed in each task.
- Show each task diff and wait for user acknowledgment before staging.
- Do not read or print `.env` values. Variable names only.
- Do not write to `data/`, `models/`, `hf-cache/`, or `secrets/` during Tasks 1-5.
- Do not start a real GPU workload, contact an external source, archive, upload, publish, or delete runtime data during Tasks 1-5.
- At most one heavy GPU service may run; all runtime GPU switching remains owned by `orchestrator/gpu_controller.py`.
- The local runtime checkpoint in Task 6 requires a fresh approval that explicitly names `data/content/` and authorizes managed GPU starts.
- The runtime checkpoint must not provision models, initialize signing credentials, change public routing, delete data, or use NAS/export variables.
- Before any commit that touches Compose, `./ai-stack config` must exit 0. This plan does not intentionally change Compose.
- Commit messages use conventional commits.

## File Map

- Create `tests/test_executable_contract.py`: guard critical operational entry points against losing their tracked executable bit.
- Restore tracked mode `100755` for the exact scripts accidentally changed by `7566f59`; no content changes.
- Delete `scripts/content_pipeline/archive.py`: remove the unproven export boundary.
- Delete `tests/test_content_pipeline_archive.py`: remove tests for the deleted NAS implementation.
- Modify `scripts/run-content-pipeline`: remove automatic NAS/archive/delete behavior and add `--max-scenes`.
- Modify `tests/test_run_content_pipeline.py`: replace NAS behavior tests with local-retention and smoke-limit tests.
- Modify `.env.example`: remove NAS variables for the deferred feature.
- Modify `docs/GETTING_STARTED.md`: document local retention and bounded smoke runs.
- Modify `docs/superpowers/specs/2026-08-04-content-pipeline-first-slice-design.md`: mark NAS behavior withdrawn and describe local-only completion.
- Modify `docs/superpowers/specs/2026-08-09-content-pipeline-stabilization-design.md`: record the already-bundled side-work commit and forward-fix sequence.
- Create `orchestrator/tests/test_agent_gpu_routing.py`: cover model-to-lane routing and acquisition scope.
- Modify `tests/test_content_pipeline_agents.py`: lock the four pipeline agents to Hermes and the storyboard token budget.
- Modify `tests/test_content_pipeline_script_stages.py`: assert the 600-second request timeout.
- Modify `tests/test_content_pipeline_storyboard.py`: assert the 600-second request timeout.
- Modify `tests/test_video_worker.py`: strengthen bounded image error and `host_paths` coverage.
- Modify this plan as tasks are completed; do not falsify the historical unchecked steps in the older plans.

---

### Task 1: Restore executable contracts without rewriting history

**Files:**
- Create: `tests/test_executable_contract.py`
- Mode-only repair: the exact paths in Step 3

**Interfaces:**
- Produces: a repository test that reads Git's index modes and requires `100755` for critical operator entry points.
- Preserves: file bytes for every mode-repaired path.

- [x] **Step 1: Write the failing executable-contract test**

Create `tests/test_executable_contract.py`:

```python
"""Tracked executable-bit contracts for operator entry points."""

from pathlib import Path
import subprocess


ROOT = Path(__file__).resolve().parents[1]
EXECUTABLE_ENTRYPOINTS = (
    "ai-stack",
    "scripts/ai-stack",
    "scripts/run-content-pipeline",
    "scripts/init-c2pa",
    "scripts/provision-video-models",
    "scripts/ai-gpu-reaper",
    "infra/scripts/preflight.sh",
    "infra/scripts/rotate-secrets.sh",
)


def test_operator_entrypoints_are_tracked_executable():
    result = subprocess.run(
        ["git", "ls-files", "--stage", "--", *EXECUTABLE_ENTRYPOINTS],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    )
    modes = {
        line.split(maxsplit=1)[1].split("\t", maxsplit=1)[1]: line.split()[0]
        for line in result.stdout.splitlines()
    }
    assert modes == {path: "100755" for path in EXECUTABLE_ENTRYPOINTS}
```

- [x] **Step 2: Run the test and verify RED**

Run:

```bash
python3 -m pytest -q tests/test_executable_contract.py
```

Expected: FAIL because commit `7566f59` records the guarded scripts as `100644`.

- [x] **Step 3: Show the test diff and the complete mode-only working-tree diff**

Run:

```bash
git diff --no-index -- /dev/null tests/test_executable_contract.py || true
git diff --summary
git diff --numstat
```

Expected: the test file plus only `100644 => 100755` mode changes; `git diff --numstat` reports `0 0` for every mode-only path. Wait for user acknowledgment before the next step.

- [x] **Step 4: Stage the exact mode repairs and test using WSL Git**

Run the following only after acknowledgment:

```bash
git add --chmod=+x -- \
  ai-stack \
  archive/scripts-stale/diagnose_rag_worker.sh \
  archive/scripts-stale/final_test.sh \
  archive/scripts-stale/fix-authelia-cookies.sh \
  archive/scripts-stale/fix-authelia.sh \
  archive/scripts-stale/fix-compose-router-missing.sh \
  archive/scripts-stale/fix_json_body.sh \
  archive/scripts-stale/fix_path_check.sh \
  archive/scripts-stale/force-fix-router-mainpy-and-rebuild.sh \
  archive/scripts-stale/phase2-test-all.sh \
  archive/scripts-stale/phase3-test-memory.sh \
  archive/scripts-stale/phase4-clean-patch-router-and-rebuild.sh \
  archive/scripts-stale/quarantine-legacy-nvidia-env-and-test-nim.sh \
  archive/scripts-stale/test_rag_complete.sh \
  archive/scripts-stale/upgrade_to_elite.sh \
  infra/scripts/preflight.sh \
  infra/scripts/rotate-secrets.sh \
  nim-diagnose.sh \
  nim-find-gpu-owner-and-test.sh \
  nim-launcher-v2.sh \
  nim-run-with-clean-gpu-window.sh \
  query_memory.py \
  scripts/ai-gpu-reaper \
  scripts/ai-os-fix-and-bootstrap.sh \
  scripts/ai-os-fix-auth-https.sh \
  scripts/ai-os-fix-compose-router-block.sh \
  scripts/ai-os-fix-compose-router-duplicate-build.sh \
  scripts/ai-os-fix-compose-router-duplicate-image.sh \
  scripts/ai-os-fix-router-pycache-perms.sh \
  scripts/ai-os-phase1-fix-image-router.sh \
  scripts/ai-os-phase1-fix-images.sh \
  scripts/ai-os-phase1-fix-router.sh \
  scripts/ai-os-phase1-image-debug-and-fix.sh \
  scripts/ai-os-phase2-fix-image-test.sh \
  scripts/ai-os-phase2-hardening.sh \
  scripts/ai-os-phase3-compose-reset.sh \
  scripts/ai-os-phase3-debug-memory.sh \
  scripts/ai-os-phase3-debug-query.sh \
  scripts/ai-os-phase3-fix-compose-qdrant-and-run.sh \
  scripts/ai-os-phase3-fix-memory-query.sh \
  scripts/ai-os-phase3-fix-router-health.sh \
  scripts/ai-os-phase3-memory-bootstrap.sh \
  scripts/ai-os-phase3-recover-router-and-fix-memory.sh \
  scripts/ai-os-phase3-router-rebuild-from-scratch.sh \
  scripts/ai-os-phase4-add-chat-and-rebuild.sh \
  scripts/ai-os-phase4-agent-chat.sh \
  scripts/ai-os-prod-fix-and-bootstrap.sh \
  scripts/ai-os-router-recover.sh \
  scripts/ai-stack \
  scripts/ask-assignment \
  scripts/check_wsl.sh \
  scripts/clean-qdrant-collections.sh \
  scripts/code-intel \
  scripts/complete_deployment.sh \
  scripts/init-c2pa \
  scripts/provision-video-models \
  scripts/repro_stream_bug.sh \
  scripts/test_vision_routing.sh \
  scripts/verify_gpu_lock.sh \
  scripts/verify_respond_as.sh \
  scripts/wait_vision_and_test.sh \
  setup_rag_worker.sh \
  test-audio.sh \
  test-core.sh \
  test-image.sh \
  test-llm.sh \
  wait-router-ready.sh
git add -- tests/test_executable_contract.py
```

- [x] **Step 5: Verify GREEN and inspect the staged scope**

Run:

```bash
python3 -m pytest -q tests/test_executable_contract.py
git diff --cached --check
git diff --cached --summary
git diff --cached --numstat
```

Expected: PASS; staged mode changes are all `100644 => 100755`, and every mode-only path reports `0 0` content lines.

- [x] **Step 6: Commit the permission repair**

```bash
git commit -m "fix(repo): restore executable permissions after Windows staging"
```

---

### Task 2: Remove automatic NAS transfer and deletion

**Files:**
- Modify: `scripts/run-content-pipeline`
- Modify: `tests/test_run_content_pipeline.py`
- Delete: `scripts/content_pipeline/archive.py`
- Delete: `tests/test_content_pipeline_archive.py`
- Modify: `.env.example`
- Modify: `docs/GETTING_STARTED.md`
- Modify: `docs/superpowers/specs/2026-08-04-content-pipeline-first-slice-design.md`

**Interfaces:**
- Preserves: `main(argv: list[str] | None) -> int`, resumable state, completion events, and local work/output paths.
- Removes: `NAS_HOST`, `NAS_SSH_USER`, `NAS_ARCHIVE_PATH`, `NAS_SSH_IDENTITY_FILE`, `archive_work_dir(...)`, and `_archive_work_dir_if_configured(...)`.
- Produces: successful completion that always retains `data/content/work/<run-id>/` locally.

- [x] **Step 1: Replace NAS behavior tests with a failing local-retention contract**

In `tests/test_run_content_pipeline.py`:

1. Remove the fixture's `NAS_HOST` monkeypatch.
2. Remove every test under the `Item B: NAS archival` section.
3. Add:

```python
def test_successful_run_keeps_local_work_dir_without_archive_stage(monkeypatch, driver):
    _stub_all_stages(monkeypatch, driver)

    exit_code = driver.main(["--topic", "Topic", "--source", "local notes"])

    assert exit_code == 0
    conn = db.connect()
    run_id = conn.execute("SELECT id FROM runs").fetchone()["id"]
    assert (driver.WORK_DIR_ROOT / run_id).is_dir()
    assert not hasattr(driver, "_archive_work_dir_if_configured")
    assert not hasattr(driver, "NAS_HOST")
```

Do not delete `tests/test_content_pipeline_archive.py` yet; RED must prove the driver still exposes the forbidden automatic archive path.

- [x] **Step 2: Run the local-retention test and verify RED**

Run:

```bash
python3 -m pytest -q tests/test_run_content_pipeline.py::test_successful_run_keeps_local_work_dir_without_archive_stage
```

Expected: FAIL because `_archive_work_dir_if_configured` and `NAS_HOST` still exist.

- [x] **Step 3: Remove the production archive/delete path**

In `scripts/run-content-pipeline`:

- remove `shutil`;
- remove `archive` from the `content_pipeline` import;
- remove all four NAS constants;
- remove `_archive_work_dir_if_configured`;
- change `_run_assembling_stage`'s already-done docstring to mention only completion-event deduplication;
- remove the `_archive_work_dir_if_configured(run_id, work_dir)` call; and
- leave `_log_run_completed_event(...)` as the only `freshly_done` post-success action.

Delete:

```text
scripts/content_pipeline/archive.py
tests/test_content_pipeline_archive.py
```

Remove the NAS variable block from `.env.example`. Replace the NAS paragraph in `docs/GETTING_STARTED.md` with:

```markdown
Pipeline work files remain under `data/content/work/<run-id>/` after a
successful run. The first slice never archives, uploads, or deletes them.
Export and retention require a later provenance-complete workflow.
```

Replace the `NAS archival` subsection in the 2026-08-04 design with a short implementation note that the behavior was withdrawn by the 2026-08-09 stabilization design because it transferred unverified artifacts and deleted local work automatically.

- [x] **Step 4: Run focused and full safety verification**

Run:

```bash
python3 -m pytest -q \
  tests/test_run_content_pipeline.py \
  tests/test_content_pipeline_db.py \
  tests/test_content_pipeline_assembly.py
rg -n -e 'NAS_HOST' -e 'NAS_SSH_USER' -e 'NAS_ARCHIVE_PATH' \
  scripts/run-content-pipeline scripts/content_pipeline .env.example docs/GETTING_STARTED.md
git diff --check
```

Expected: tests PASS; `rg` returns no matches in the active pipeline, environment example, or operator guide. A historical explanation may remain only in the dated design specs.

- [x] **Step 5: Show the complete Task 2 diff and wait for acknowledgment**

Show exactly:

```bash
git diff -- \
  scripts/run-content-pipeline \
  scripts/content_pipeline/archive.py \
  tests/test_content_pipeline_archive.py \
  tests/test_run_content_pipeline.py \
  .env.example \
  docs/GETTING_STARTED.md \
  docs/superpowers/specs/2026-08-04-content-pipeline-first-slice-design.md
```

- [x] **Step 6: Stage exact acknowledged paths and commit**

```bash
git add -- \
  scripts/run-content-pipeline \
  scripts/content_pipeline/archive.py \
  tests/test_content_pipeline_archive.py \
  tests/test_run_content_pipeline.py \
  .env.example \
  docs/GETTING_STARTED.md \
  docs/superpowers/specs/2026-08-04-content-pipeline-first-slice-design.md
git commit -m "fix(content-pipeline): keep generated artifacts local"
```

---

### Task 3: Add bounded smoke-run scene limiting

**Files:**
- Modify: `scripts/run-content-pipeline`
- Modify: `tests/test_run_content_pipeline.py`

**Interfaces:**
- Produces: CLI option `--max-scenes N`, where `N >= 1`.
- Applies: only before a newly generated storyboard is persisted.
- Rejects: any `--resume RUN_ID --max-scenes N` when the run already contains scenes, without changing run or scene state.
- Preserves: default unlimited/full storyboard behavior when the option is omitted.

- [x] **Step 1: Add failing argument and behavior tests**

Add to `tests/test_run_content_pipeline.py`:

```python
def test_max_scenes_rejects_nonpositive_values(driver):
    with pytest.raises(SystemExit) as exc:
        driver._parse_args(["--topic", "Topic", "--max-scenes", "0"])
    assert exc.value.code == 2


def test_new_run_max_scenes_persists_only_requested_prefix(monkeypatch, driver):
    scenes = [
        {
            "index": index,
            "narration_text": f"Scene {index}",
            "visual_prompt": f"visual {index}",
            "media_type": "image",
            "duration_hint_seconds": 3.0,
        }
        for index in range(4)
    ]
    _stub_all_stages(monkeypatch, driver, scenes=scenes)

    exit_code = driver.main([
        "--topic", "Topic", "--source", "local notes", "--max-scenes", "2",
    ])

    assert exit_code == 0
    conn = db.connect()
    run_id = conn.execute("SELECT id FROM runs").fetchone()["id"]
    assert [row["scene_index"] for row in db.get_scenes(conn, run_id)] == [0, 1]


def test_resume_rejects_max_scenes_after_scenes_exist_without_mutation(driver, capsys):
    conn = db.connect()
    run_id = "existing-scenes"
    db.create_run(conn, run_id, "Topic", "tech-ai-news")
    db.save_scenes(conn, run_id, [{
        "index": 0,
        "narration_text": "Keep me",
        "visual_prompt": "still here",
        "media_type": "image",
        "duration_hint_seconds": 3.0,
    }])
    db.update_run_status(conn, run_id, "generating")

    exit_code = driver.main(["--resume", run_id, "--max-scenes", "1"])

    assert exit_code == 2
    assert db.get_run(conn, run_id)["status"] == "generating"
    assert len(db.get_scenes(conn, run_id)) == 1
    assert "already has persisted scenes" in capsys.readouterr().err
```

- [x] **Step 2: Run the three tests and verify RED**

Run:

```bash
python3 -m pytest -q \
  tests/test_run_content_pipeline.py::test_max_scenes_rejects_nonpositive_values \
  tests/test_run_content_pipeline.py::test_new_run_max_scenes_persists_only_requested_prefix \
  tests/test_run_content_pipeline.py::test_resume_rejects_max_scenes_after_scenes_exist_without_mutation
```

Expected: FAIL because `_parse_args` does not recognize `--max-scenes`.

- [x] **Step 3: Implement the minimal smoke limit**

In `_parse_args`:

```python
parser.add_argument(
    "--max-scenes",
    type=int,
    metavar="N",
    help="Persist only the first N storyboard scenes for a bounded smoke run",
)
```

After source-count validation:

```python
if args.max_scenes is not None and args.max_scenes < 1:
    parser.error("--max-scenes must be at least 1")
```

Change the storyboard stage signature and slicing:

```python
def _run_storyboard_stage(conn, run_id, script_text, max_scenes=None) -> None:
    run = db.get_run(conn, run_id)
    if run["status"] != "storyboarding":
        return
    print(f"run {run_id} — storyboarding...")
    scenes = storyboard.generate_storyboard(ORCHESTRATOR_BASE, script_text)
    if max_scenes is not None:
        scenes = scenes[:max_scenes]
    db.save_scenes(conn, run_id, scenes)
    db.update_run_status(conn, run_id, "generating")
```

Before `_start_or_load_run(conn, args)` in `main`, reject mutation of already-persisted scenes:

```python
if args.resume and args.max_scenes is not None and db.get_scenes(conn, args.resume):
    print(
        f"run {args.resume} already has persisted scenes; "
        "--max-scenes can only be applied before storyboarding",
        file=sys.stderr,
    )
    return 2
```

Pass `args.max_scenes` into `_run_storyboard_stage(...)`.

- [x] **Step 4: Run focused and full driver tests**

```bash
python3 -m pytest -q tests/test_run_content_pipeline.py
python3 -m py_compile scripts/run-content-pipeline
git diff --check
```

Expected: PASS.

- [x] **Step 5: Show the complete Task 3 diff and wait for acknowledgment**

```bash
git diff -- scripts/run-content-pipeline tests/test_run_content_pipeline.py
```

- [x] **Step 6: Stage exact acknowledged paths and commit**

```bash
git add -- scripts/run-content-pipeline tests/test_run_content_pipeline.py
git commit -m "feat(content-pipeline): add bounded smoke runs"
```

---

### Task 4: Lock the already-landed runtime fixes behind regression tests

**Files:**
- Create: `orchestrator/tests/test_agent_gpu_routing.py`
- Modify: `tests/test_content_pipeline_agents.py`
- Modify: `tests/test_content_pipeline_script_stages.py`
- Modify: `tests/test_content_pipeline_storyboard.py`
- Modify: `tests/test_video_worker.py`
- Review only unless a test exposes a defect: `orchestrator/main.py`, `orchestrator/gpu_controller.py`, `orchestrator/agents/*.py`, `scripts/content_pipeline/script_stages.py`, `scripts/content_pipeline/storyboard.py`, `services/job-worker/worker.py`

**Interfaces:**
- Validates: `select_model_route(agent.model.model_name) -> (model_name, gpu_lane)` and `gpu.acquire(gpu_lane)` around `await agent.run(...)`.
- Validates: all four content-pipeline agents use `local-hermes`; storyboard uses `model_settings={"max_tokens": 4096}`.
- Validates: script/storyboard HTTP calls use 600 seconds.
- Validates: image jobs return configured host paths and bounded diagnostic details.

The production behavior in this task already landed in `7566f59`; this task adds characterization/regression tests rather than pretending to perform a new RED implementation cycle. If a characterization test fails, stop and use systematic debugging plus test-driven development for that specific defect.

- [x] **Step 1: Add the agent GPU acquisition tests**

Create `orchestrator/tests/test_agent_gpu_routing.py`:

```python
"""Agent endpoints acquire the lane selected by the agent's model."""

from contextlib import contextmanager
from types import SimpleNamespace

from fastapi.testclient import TestClient

import main


client = TestClient(main.app, raise_server_exceptions=False)


class FakeAgent:
    def __init__(self, model_name, events):
        self.model = SimpleNamespace(model_name=model_name)
        self._events = events

    async def run(self, value):
        self._events.append(("run", value))
        return SimpleNamespace(output="ok")


def _exercise(monkeypatch, model_name):
    events = []
    agent = FakeAgent(model_name, events)

    @contextmanager
    def acquire(lane):
        events.append(("enter", lane))
        yield
        events.append(("exit", lane))

    monkeypatch.setitem(main.AGENTS, "lane-test", agent)
    monkeypatch.setattr(main.gpu, "acquire", acquire)
    monkeypatch.setattr(main, "record_turn", lambda **kwargs: None)

    response = client.post("/v1/agents/lane-test/run", json={"input": "hello"})
    return response, events


def test_hermes_agent_runs_inside_hermes_lane(monkeypatch):
    response, events = _exercise(monkeypatch, "local-hermes")
    assert response.status_code == 200
    assert events == [("enter", "HERMES"), ("run", "hello"), ("exit", "HERMES")]


def test_cpu_agent_runs_inside_cpu_lane(monkeypatch):
    response, events = _exercise(monkeypatch, "local-llm")
    assert response.status_code == 200
    assert events == [("enter", "CPU"), ("run", "hello"), ("exit", "CPU")]
```

- [x] **Step 2: Strengthen content-agent and timeout assertions**

Add to `tests/test_content_pipeline_agents.py`:

```python
def test_pipeline_agents_use_on_demand_hermes():
    for name in ("script-outline", "script-expand", "script-polish", "storyboard"):
        assert AGENTS[name].model.model_name == "local-hermes"


def test_storyboard_has_larger_response_budget():
    assert AGENTS["storyboard"].model_settings == {"max_tokens": 4096}
```

In the fake `requests.post` functions in the script-stage and storyboard tests, capture `timeout`, then assert:

```python
assert captured_timeouts == [600, 600, 600]
```

for the three script calls, and:

```python
assert captured["timeout"] == 600
```

for storyboard generation.

- [x] **Step 3: Strengthen worker diagnostics without changing its public success shape**

In `tests/test_video_worker.py`, update the existing image rejection case to assert that the returned error contains the bounded ComfyUI `node_errors` detail. In `test_image_job_retains_result_contract_and_prompt_heartbeat_cleanup`, add:

```python
host_output_root = tmp_path / "host-output"
monkeypatch.setattr(worker, "COMFY_OUTPUT_HOST_DIR", str(host_output_root))
```

Then change the result assertion's `host_paths` value to:

```python
"host_paths": [str(host_output_root / "renders" / "still image.png")],
```

This uses the existing `ImageLifecycleHttp` fake and does not create a second worker harness.

- [x] **Step 4: Run focused characterization tests**

```bash
python3 -m pytest -q \
  orchestrator/tests/test_agent_gpu_routing.py \
  tests/test_content_pipeline_agents.py \
  tests/test_content_pipeline_script_stages.py \
  tests/test_content_pipeline_storyboard.py \
  tests/test_gpu_controller.py \
  tests/test_video_worker.py
```

Expected: PASS against the behavior already landed in `7566f59`.

- [x] **Step 5: Show the test-only Task 4 diff and wait for acknowledgment**

If production code did not require correction, show only the five test-file diffs. If a test exposed a defect, include the minimal production correction and its RED/GREEN evidence.

- [x] **Step 6: Stage exact acknowledged paths and commit**

```bash
git add -- \
  orchestrator/tests/test_agent_gpu_routing.py \
  tests/test_content_pipeline_agents.py \
  tests/test_content_pipeline_script_stages.py \
  tests/test_content_pipeline_storyboard.py \
  tests/test_video_worker.py
git commit -m "test(content-pipeline): cover runtime routing fixes"
```

---

### Task 5: Align documentation and run the complete non-runtime gate

**Files:**
- Modify: `docs/GETTING_STARTED.md`
- Modify: `docs/superpowers/plans/2026-08-04-content-pipeline-first-slice.md`
- Modify: `docs/superpowers/specs/2026-08-09-content-pipeline-stabilization-design.md`
- Modify: `docs/superpowers/plans/2026-08-09-content-pipeline-stabilization.md`

**Interfaces:**
- Documents: local retention, `--max-scenes`, exact resume behavior, current implementation status, and the separate runtime approval gate.

- [x] **Step 1: Update operator documentation**

In the content-pipeline section of `docs/GETTING_STARTED.md`:

- add the exact bounded command:

```bash
scripts/run-content-pipeline \
  --topic "Why explicit GPU scheduling matters for local AI" \
  --source "Local AI services share one GPU. Explicit scheduling prevents VRAM contention and stops idle heavy workloads." \
  --max-scenes 3
```

- state that `--max-scenes` applies before storyboard persistence and must not be supplied when resuming a run that already has scenes;
- state that work directories and final videos remain local and are never automatically archived or deleted; and
- retain the existing `--resume <run-id>` command.

- [x] **Step 2: Add honest status notes to the dated plans/spec**

At the top of `docs/superpowers/plans/2026-08-04-content-pipeline-first-slice.md`, add:

```markdown
> **Implementation status (2026-08-09):** The first-slice code landed in
> `838507c` with follow-up corrections in `443177d` and `7566f59`. The
> unchecked boxes below preserve the original prescribed sequence; they are
> not a claim that the code is absent. Current stabilization and runtime-proof
> work is tracked in
> `docs/superpowers/plans/2026-08-09-content-pipeline-stabilization.md`.
```

In the 2026-08-09 design, add an implementation note that `7566f59` bundled the approved design and pre-existing side-work fixes, so the plan validates those fixes forward instead of rewriting the commit.

Check off this stabilization plan's completed steps only after their command output has been observed.

- [x] **Step 3: Run the complete non-destructive verification suite**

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
python3 -m py_compile scripts/run-content-pipeline
./ai-stack config >/dev/null
git diff --check
```

Expected: all tests and commands exit 0. The launcher test's intentional zero-second timeout diagnostic may appear while the test itself still reports PASS.

- [x] **Step 4: Verify repository and runtime safety state**

```bash
git status --short --branch
git diff --stat
git diff --summary
git ls-files -- .env secrets data hf-cache models
docker ps --format '{{.Names}}' | grep -E \
  '^(ai-hermes-vllm|ai-code-vllm|ai-vision|ai-comfyui)$' || true
```

Expected: no protected runtime path is tracked and no heavy GPU service was started by Tasks 1-5.

- [x] **Step 5: Show the complete remaining docs/plan diff and wait for acknowledgment**

Do not stage until the user has read the four files.

- [x] **Step 6: Stage exact acknowledged docs and commit**

```bash
git add -- \
  docs/GETTING_STARTED.md \
  docs/superpowers/plans/2026-08-04-content-pipeline-first-slice.md \
  docs/superpowers/specs/2026-08-09-content-pipeline-stabilization-design.md \
  docs/superpowers/plans/2026-08-09-content-pipeline-stabilization.md
git commit -m "docs(content-pipeline): document local smoke workflow"
```

---

### Task 6: Separately approved local runtime checkpoint

**Files:**
- Runtime output only after explicit approval: `data/content/`
- No tracked file changes expected

**Interfaces:**
- Consumes: the committed Tasks 1-5 branch and existing local model/signing assets.
- Produces: one local 2-3-scene MP4 plus persisted resumable state and a runtime report.

- [x] **Step 1: Stop and request explicit runtime authorization**

Ask the user to approve all of the following in one clear checkpoint:

- writing pipeline state, work artifacts, narration, subtitles, and the final MP4 under `/home/workbench/ai-os/data/content/`;
- rebuilding only `ai-orchestrator` and `ai-job-worker` images from reviewed tracked code;
- starting managed Hermes and ComfyUI GPU workloads through the existing controller; and
- stopping those heavy workloads after the proof.

Do not proceed on a generic approval that does not name `data/content/`.

- [x] **Step 2: Run read-only runtime preflight after approval**

```bash
./ai-stack config >/dev/null
./ai-stack status
./ai-stack video-status
./ai-stack gpu-status
```

If required models or signing identity are missing, stop and request separate authorization; do not provision or initialize them in this task.

- [x] **Step 3: Rebuild only reviewed application images and start CPU services**

```bash
./ai-stack compose build ai-orchestrator ai-job-worker
./ai-stack core
./ai-stack voice
./ai-stack compose up -d --no-deps ai-job-worker
```

Do not use `down`, `down -v`, prune, recreate volumes, or rebuild databases.

- [x] **Step 4: Run the bounded local-only pipeline**

Ensure export variables are not passed to the command. Run:

```bash
scripts/run-content-pipeline \
  --topic "Why explicit GPU scheduling matters for local AI" \
  --source "Local AI services share one GPU. Explicit scheduling prevents VRAM contention and stops idle heavy workloads." \
  --max-scenes 3
```

Record the printed run ID without printing source contents from the database.

- [x] **Step 5: Verify local output and GPU invariants**

Resolve only the newest completed run's output path, then inspect it:

```bash
AIOS_PROOF_OUTPUT="$(python3 - <<'PY'
import sqlite3

conn = sqlite3.connect("data/content/pipeline.sqlite")
row = conn.execute(
    "SELECT video_path FROM final_output ORDER BY created_at DESC LIMIT 1"
).fetchone()
if row is None:
    raise SystemExit("no completed pipeline output found")
print(row[0])
PY
)"
ffprobe -v error \
  -show_entries format=duration,size \
  -show_entries stream=codec_type,codec_name,width,height \
  -of json "$AIOS_PROOF_OUTPUT"
./ai-stack gpu-status
```

Verify:

- the file is a non-empty MP4 under `data/content/output/`;
- video and audio streams are present;
- duration is positive;
- exactly 1-3 scene records exist for the run;
- the run is `done` and final output has a SHA-256 record;
- Hermes and ComfyUI were never concurrently running; and
- no archive, upload, or public route was used.

Read only the new run's status/count/hash metadata; never dump source text or unrelated rows.

Use this exact metadata-only query:

```bash
python3 - <<'PY'
import json
import sqlite3

conn = sqlite3.connect("data/content/pipeline.sqlite")
conn.row_factory = sqlite3.Row
row = conn.execute(
    "SELECT r.id, r.status, f.video_path, f.sha256, "
    "(SELECT COUNT(*) FROM scenes s WHERE s.run_id = r.id) AS scene_count "
    "FROM runs r JOIN final_output f ON f.run_id = r.id "
    "ORDER BY f.created_at DESC LIMIT 1"
).fetchone()
if row is None:
    raise SystemExit("no completed pipeline run found")
print(json.dumps(dict(row), sort_keys=True))
PY
```

- [x] **Step 6: Stop heavy GPU workloads and report**

```bash
./ai-stack gpu-stop
./ai-stack gpu-status
git status --short --branch
```

Report elapsed time, scene count, output path, duration, codecs, final status, GPU stop result, and any failure. Do not delete the proof output or work directory.

If the runtime checkpoint exposes a tracked-code defect, stop, use systematic debugging and test-driven development, show the new diff, and create a separate review milestone before staging.
