# WSL Storage Relocation Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Move the live `NVIDIA-Workbench` WSL distribution from `C:` to the local `K:` NVMe and restore the previously running AI services.

**Architecture:** Use WSL's native `--manage ... --move` operation after a controlled shutdown. Preserve Linux paths and Docker configuration, verify the new registration and filesystem, then restore only the containers that were running before the move.

**Tech Stack:** Windows 11, PowerShell, WSL 2.5.10, Docker Desktop, Docker Compose, ext4 VHDX

**Spec:** `docs/superpowers/specs/2026-08-13-wsl-storage-relocation-design.md`

## Global Constraints

- Destination is exactly `K:\WSL\NVIDIA-Workbench` on the local NTFS NVMe.
- Do not edit Compose, LibreChat, or Linux filesystem paths.
- Do not delete or modify either recovery VHDX on `J:`.
- Do not use `wsl --unregister` or manually move an active VHDX.
- Stop on any relocation or filesystem-startup error and preserve all copies.
- Docker cleanup, compaction, and NAS transfer are separate follow-up tasks.

---

### Task 1: Capture Preflight State

**Files:**
- Read: `C:\Users\bsmit\AppData\Local\NVIDIA Corporation\AI Workbench Distro\ext4.vhdx`
- Read: `J:\WSL-Recovery\NVIDIA-Workbench-2026-08-13\ext4-stopped-before-repair.vhdx`
- Create: `K:\WSL\` (destination parent only)

**Interfaces:**
- Consumes: Current Windows volume, WSL, Docker, and VHDX state.
- Produces: An in-memory list of running container names and validated source, destination, and recovery paths.

- [ ] **Step 1: Confirm volume capacity and filesystem**

  Run `Get-Volume -DriveLetter C,K` and require `K:` to be healthy NTFS with more free space than the source VHDX size plus 100 GiB.

- [ ] **Step 2: Confirm source and recovery files**

  Inspect both paths with `Get-Item -Force`; require nonzero sizes and retain the results for the final report.

- [ ] **Step 3: Confirm destination is unused**

  Require `K:\WSL\NVIDIA-Workbench` not to exist. Create only `K:\WSL` when needed.

- [ ] **Step 4: Record running services**

  Store `docker ps --format '{{.Names}}'` in a PowerShell array and report the count before shutdown.

- [ ] **Step 5: Verify WSL identity and repository**

  Run `id`, `df -hT /`, and `test -d /home/workbench/ai-os` inside `NVIDIA-Workbench`.

### Task 2: Perform Controlled Relocation

**Files:**
- Move through WSL: registered `NVIDIA-Workbench` VHDX
- Destination: `K:\WSL\NVIDIA-Workbench`

**Interfaces:**
- Consumes: Validated paths and running-container list from Task 1.
- Produces: A stopped WSL distribution registered at the `K:` destination.

- [ ] **Step 1: Stop running containers gracefully**

  Pass the captured running container names to `docker stop` with a bounded timeout. Preserve the name list for Task 4.

- [ ] **Step 2: Stop Docker Desktop**

  Quit Docker Desktop normally, confirm `docker info` no longer reaches the engine, and terminate remaining Docker Desktop UI/backend processes only if the normal quit does not complete.

- [ ] **Step 3: Shut down WSL**

  Run `wsl.exe --shutdown` and verify `wsl.exe --list --running` shows no running distributions.

- [ ] **Step 4: Move the distribution**

  Run `wsl.exe --manage NVIDIA-Workbench --move K:\WSL\NVIDIA-Workbench` and require exit code 0. On any nonzero exit, stop without deleting or unregistering anything.

### Task 3: Verify WSL and Storage

**Files:**
- Read: `K:\WSL\NVIDIA-Workbench\**\*.vhdx`
- Read: WSL registration under `HKCU:\Software\Microsoft\Windows\CurrentVersion\Lxss`

**Interfaces:**
- Consumes: Relocated distribution from Task 2.
- Produces: Verified WSL startup, filesystem access, and Windows capacity recovery.

- [ ] **Step 1: Confirm registration and VHDX destination**

  Match the `DistributionName` value `NVIDIA-Workbench` and require its `BasePath` to resolve beneath `K:\WSL\NVIDIA-Workbench`. Locate the destination VHDX and report its size.

- [ ] **Step 2: Start and identify the distribution**

  Run `wsl.exe -d NVIDIA-Workbench -- id` and require UID 1000 user `workbench`.

- [ ] **Step 3: Verify Linux filesystem and repository**

  Run `df -hT /`, require `/home/workbench/ai-os` to exist, create and remove `/home/workbench/.wsl-move-write-test`, and require both operations to succeed.

- [ ] **Step 4: Confirm Windows capacity recovery**

  Report free space on `C:` and `K:` and confirm the old source VHDX path no longer contains the live 626 GiB file.

### Task 4: Restore and Verify AI Services

**Files:**
- Read: Existing Docker Desktop state and existing containers
- Read: Existing `ai-os` Compose configuration

**Interfaces:**
- Consumes: Captured running-container list from Task 1 and verified WSL state from Task 3.
- Produces: Restored Docker engine, containers, LibreChat, and LiteLLM.

- [ ] **Step 1: Start Docker Desktop**

  Launch `C:\Program Files\Docker\Docker\Docker Desktop.exe` hidden and poll `docker info` until the engine responds or a two-minute deadline is reached.

- [ ] **Step 2: Restore the prior running set**

  Compare `docker ps` with the captured list. Start any captured container that did not restart automatically; do not start containers that were stopped before migration.

- [ ] **Step 3: Verify container state**

  Require every captured name to appear in `docker ps`; report health states separately so an unhealthy service is not presented as successful.

- [ ] **Step 4: Verify application endpoints**

  Require HTTP success from LibreChat at `http://localhost:3080` and LiteLLM at its configured local endpoint. Inspect container logs if either check fails.

- [ ] **Step 5: Produce final migration report**

  Report the destination VHDX path and size, free-space change on `C:` and `K:`, WSL identity/filesystem results, restored container count, endpoint results, and confirmation that the `J:` recovery images were untouched.
