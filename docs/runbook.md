# ai-os Runbook

Incident playbooks for the canonical six-file Compose project. Run every command
from the repository root. The `./ai-stack` launcher supplies the correct project
name, project directory, `.env`, and Compose files without printing secret
values.

Start every investigation with a non-destructive snapshot:

```bash
./ai-stack config
./ai-stack status
./ai-stack gpu-status
```

Do **not** use `docker compose down -v`, Docker prune, or deletion of
bind-mounted directories (`data/`, `hf-cache/`, `models/`, or `secrets/`) as a
troubleshooting step. Those actions can destroy persistent state or expensive
model caches.

---

## Compose config failure

**Symptoms**

- A launcher command exits before creating or starting a container.
- Compose reports a YAML, interpolation, missing file, or required-variable
  error.

**Diagnosis**

```bash
./ai-stack config
```

Do not fall back to a shorter bare `docker compose` command: it may omit one of
the six required files or resolve paths against the wrong directory. Common
causes are malformed YAML, a missing `.env`, a required variable whose value is
unset, or a service attached to an undefined network.

**Fix and verification**

Correct only the reported repository configuration, without displaying `.env`
contents, then rerun:

```bash
./ai-stack config
./ai-stack status
```

`config` must exit zero before any Compose milestone is committed.

---

## Bind path incorrectly rooted below `compose/`

**Symptoms**

- A service sees an empty directory even though the expected repository data is
  present.
- A resolved mount source contains `/ai-os/compose/data`,
  `/ai-os/compose/hf-cache`, or another unexpected `/compose/` prefix.

**Diagnosis**

List resolved bind sources for the default/core services without printing
service environment values:

```bash
./ai-stack compose config --format json \
  | jq -r '[.services[]?.volumes[]? | select(.type == "bind") | .source] | unique[]'
```

Profile-less `config` omits optional profile services. Add the target service's
profile before `config`; for example, to inspect media-router mounts:

```bash
./ai-stack compose --profile media config --format json \
  | jq -r '[.services[]?.volumes[]? | select(.type == "bind") | .source] | unique[]'
```

For an existing container, inspect only its mount map:

```bash
docker inspect --format '{{range .Mounts}}{{println .Source "->" .Destination}}{{end}}' <container>
```

Canonical relative paths resolve from the repository root because the launcher
sets `--project-directory`. If the source is below `compose/`, verify that the
command came through `./ai-stack` and that the Compose entry itself is rooted as
intended.

**Verification**

```bash
./ai-stack config
./ai-stack compose --profile media config --format json \
  | jq -r '[.services[]?.volumes[]? | select(.type == "bind") | .source] | unique[]'
```

Do not move, copy, or delete the existing bind-mounted directory to compensate
for a bad resolved path.

---

## GPU target container has not been created

**Symptoms**

- The orchestrator reports `No such container` when it tries to select a heavy
  lane.
- `./ai-stack gpu-status` shows no row for the requested target.

**Diagnosis**

```bash
./ai-stack gpu-status
./ai-stack compose logs --tail=100 ai-orchestrator
```

**Fix**

Create and start exactly the target you need through its launcher command:

```bash
./ai-stack hermes
# or: ./ai-stack coder
# or: ./ai-stack vision
# or: ./ai-stack comfy
```

The selected command stops competing heavy containers first and uses a scoped
`up --no-deps` for its target. It does not remove containers, volumes, data, or
model caches. First use may pull an image, build it, or download model weights.
The coder service instead reuses the read-only
`models/Qwen2.5-Coder-7B-Instruct` checkpoint already in this repository.

---

## Heavy-lane readiness timeout or OOM

**Symptoms**

- A heavy launcher command reports that its target did not become ready before
  the timeout.
- Logs contain `CUDA out of memory`, a model download error, or a failed health
  probe.
- `nvidia-smi` shows a competing process still occupying VRAM.

**Diagnosis**

```bash
./ai-stack gpu-status
./ai-stack status
./ai-stack compose logs --tail=200 <target-service>
df -h .
```

On a first start, distinguish active image/model download from a stalled or OOM
process. Do not start another heavy target while diagnosing the first.

**Safe recovery**

```bash
./ai-stack gpu-stop
./ai-stack gpu-status
```

After VRAM is released and disk capacity is adequate, retry only the required
target with `./ai-stack hermes`, `coder`, `vision`, or `comfy`. A failed start is
reported to the caller; the controller does not mark that lane active or
automatically restore an earlier service.

---

## GPU stop and status

Use these before and after any heavy workload switch:

```bash
./ai-stack gpu-status
./ai-stack gpu-stop
./ai-stack gpu-status
```

`gpu-stop` stops the managed Hermes, coder, vision, and ComfyUI services plus the
known legacy HunyuanVideo and voice-clone containers when present. It does not
stop CPU Ollama or CPU Florence detection, and it does not delete anything.

---

## n8n is healthy internally but unavailable on localhost

The repository configuration publishes n8n only on
`http://127.0.0.1:5678`. It intentionally does not expose n8n publicly.

**Diagnosis**

```bash
./ai-stack status
docker inspect --format '{{json .HostConfig.PortBindings}}' ai-n8n
curl -fsS http://127.0.0.1:5678/ >/dev/null
```

If the container is healthy but the inspection output has no localhost binding,
the live container likely predates the repository change. Documentation checks
do not recreate it; scoped runtime application belongs to Task 8.

After the Task 8 diff and runtime action are approved, recreate only n8n while
preserving its bind-mounted state:

```bash
./ai-stack compose up -d --no-deps --force-recreate n8n
./ai-stack status
curl -fsS http://127.0.0.1:5678/ >/dev/null
```

Do not add a wildcard host binding or start nginx as a workaround.

---

## media-router import failure or missing network

The media-router is intentionally limited to local startup, health, and
packaging troubleshooting. It exposes no generation or job API; real generation
stays behind the orchestrator's GPU scheduling and provenance controls.

**Missing `ai-media-net`**

The Compose service joins an external local Docker network. Check it without
changing state:

```bash
docker network inspect ai-media-net
```

If Docker reports that it does not exist, create only that local bridge, then
start the service:

```bash
docker network create ai-media-net
./ai-stack media
```

This network creation does not publish a host port. The repository mapping is
localhost-only at `127.0.0.1:8080`.

**`Could not import module "router"`**

Inspect the configured build context, working directory, command, and live logs
without displaying environment values:

```bash
./ai-stack compose --profile media config --format json \
  | jq '.services["media-router"] | {build, working_dir, command, volumes, ports}'
./ai-stack compose logs --tail=200 media-router
docker inspect --format 'WorkingDir={{.Config.WorkingDir}} Cmd={{json .Config.Cmd}}' media-router
```

The expected image uses `/app`, copies only the health-only `router.py` into
that directory, and launches `python -m uvicorn router:app --host 0.0.0.0
--port 8080`. The app exposes exactly `GET /health`. A bind mount over `/app`, a
different working directory, or a command pointing at the wrong module
recreates the import failure.

After packaging is corrected and reviewed:

```bash
./ai-stack media
curl -fsS http://127.0.0.1:8080/health
```

---

## nginx is excluded from core

`./ai-stack core` intentionally does not start nginx because the current nginx
service binds host port 80. Confirm its state with:

```bash
./ai-stack status
./ai-stack compose stop nginx
```

Changing nginx public routing, firewall rules, DNS, Cloudflare, or Windows
settings requires explicit user approval and is not part of this milestone. Do
not start nginx or publish any service beyond localhost to troubleshoot local
access.

---

## Model fails to load

**Symptoms**

- A service is running but its readiness endpoint remains unavailable.
- Logs show Hugging Face retries, an incompatible CUDA/PyTorch build, or OOM.

**Diagnosis**

```bash
./ai-stack status
./ai-stack gpu-status
./ai-stack compose logs --tail=200 <service>
df -h .
```

RTX 5090 workloads require a compatible Blackwell image (CUDA 12.8+ and
PyTorch 2.6+). An interrupted cache download or insufficient disk may also be
visible in logs. Do not delete `hf-cache/` or model directories. Stop the target
with `./ai-stack compose stop <service>` and obtain explicit approval before any
cache repair or image replacement.

---

## Video generation

**Missing model file**

```
ERROR: existing file does not match the pinned size/checksum ...
```
or the job errors before submission. Run the provisioner for the preset you
need; it is safe to re-run and skips files that already match:

```bash
./ai-stack video-models fast
./ai-stack video-models quality
```

**Checksum mismatch on an existing file**

The provisioner **never overwrites or deletes** a mismatched file — move or
remove it manually, then re-run `video-models`:

```bash
mv data/comfyui/ComfyUI/models/<path> data/comfyui/ComfyUI/models/<path>.bad
./ai-stack video-models <preset>
```

**Signing identity missing or invalid**

Video jobs fail closed (no unsigned output is ever published) if
`secrets/c2pa/private-key.pem` / `certificate.pem` are missing or unreadable:

```bash
./ai-stack video-signing-init
```

Idempotent — running it again with a valid identity in place does nothing
and never prints the private key. If it refuses with "unexpected content",
something other than the two identity files is in `secrets/c2pa/`; move it
aside and re-run.

**ComfyUI node-compatibility error**

The curated workflows require specific native nodes (`EmptyHunyuanLatentVideo`,
`Wan22ImageToVideoLatent`, `CreateVideo`, `SaveVideo`, …). A missing-node error
means the ComfyUI image/source is out of date relative to
[the design spec](superpowers/specs/2026-08-02-on-demand-text-to-video-design.md).
Do not hand-edit the workflow JSON to work around it — rebuild the pinned
image instead:

```bash
./ai-stack compose --profile gen build comfyui
```

**Cancellation**

```bash
curl -s -X POST http://127.0.0.1:8001/v1/jobs/<job-id>/cancel | jq .
```
A `queued` job becomes `cancelled` immediately; a `running` job becomes
`cancel_requested` and then `cancelled` once the worker observes it. No
partial or unsigned output is ever published for a cancelled job.

**Timeout**

Fast jobs are bounded at 1800s, quality at 3600s, from job submission. A
timeout produces a job `error`, never a partial result. Check
`./ai-stack gpu-status` for stuck GPU state and `./ai-stack compose logs
--tail=200 ai-job-worker` for the underlying ComfyUI error.

**VRAM / OOM**

Same diagnosis as [Model fails to load](#model-fails-to-load) above — check
`nvidia-smi` via `./ai-stack gpu-status` and the worker/ComfyUI logs. Only
one heavy-VRAM workload runs at a time; a stuck previous workload can be
cleared with `./ai-stack gpu-stop`.

**Output path / "video not found"**

`GET /v1/jobs/<job-id>/video` only ever serves the canonical verified final
(`data/video/verified/aios_video_<job-id>.mp4`) for a job that is `type:
video`, `status: done`, and has verified provenance — never a raw ComfyUI
output, a `.partial` file, or a caller-supplied path. A 404 here means the
job isn't in that exact state; check `GET /v1/jobs/<job-id>` first.

**Idle shutdown didn't happen / happened too soon**

ComfyUI stops automatically `GPU_GEN_IDLE_STOP_SEC` seconds (default 120)
after the last generation lease releases, and only if no new job started in
that window. Set `GPU_GEN_IDLE_STOP_SEC=0` in `.env` to disable it entirely
for troubleshooting. This never restores a previously evicted workload.

**Rollback**

Stops the video workload without deleting any downloaded model, generated
clip, or the signing identity:

```bash
./ai-stack gpu-stop
./ai-stack compose stop ai-job-worker
```

---

## Voice clone refuses to start

The consent-gated clone service is separate from canonical `./ai-stack voice`.
Its `compose/voice-clone.yml` fragment is outside the six-file project and the
service refuses startup unless both the global consent flag and a per-subject
consent token are valid.

After confirming the legal right to clone the voice and intentionally preparing
the required consent values, its separate command is:

```bash
docker compose -f docker-compose.yml -f compose/voice-clone.yml \
  --profile voice-clone up -d --no-deps ai-tts-clone
```

This bare Compose command is the documented exception because the fragment is
not part of the launcher project. It is GPU-heavy; `./ai-stack gpu-stop` stops
the known legacy clone container when present.

---

## Secret rotation

Credential rotation is not a general troubleshooting step and requires explicit
approval. `make rotate-secrets` changes repository-local credentials, and
rotating `AIOS_CONSENT_HMAC_KEY` invalidates existing voice/face consent tokens.
Plan the affected service restarts and use `./ai-stack compose stop <service>`
plus the appropriate launcher start command; do not rotate credentials during
this milestone.

---

## Safe rollback and service restart

Stop only the affected canonical service while preserving all state:

```bash
./ai-stack compose stop <service>
./ai-stack status
```

For heavy services, prefer the lane controls:

```bash
./ai-stack gpu-stop
./ai-stack gpu-status
```

After a reviewed configuration rollback, start only the required scope:

```bash
./ai-stack core
./ai-stack compose up -d --no-deps <cpu-service>
```

Never use `down -v`, Docker prune, or delete a bind-mounted directory during
rollback. If recovery would require replacing a database, recreating a volume,
changing credentials, or changing public routing, stop and obtain explicit user
approval.

---

## Where to look first

| Symptom | First place to check |
|---|---|
| Canonical config fails | `./ai-stack config` |
| Service is stopped or unhealthy | `./ai-stack status` |
| Heavy service times out or OOMs | `./ai-stack gpu-status` and scoped service logs |
| Video job stuck, errors, or won't verify | [Video generation](#video-generation) |
| Chat returns a model error | `./ai-stack compose logs --tail=100 ai-orchestrator` |
| n8n is unreachable locally | Inspect `ai-n8n` port bindings; do not add a public route |
| media-router import fails | Inspect its working directory, command, and package layout |
| Everything is slow | `./ai-stack gpu-status` and `docker stats --no-stream` |
