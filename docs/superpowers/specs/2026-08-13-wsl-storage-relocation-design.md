# WSL Storage Relocation Design

**Date:** 2026-08-13

## Objective

Relocate the live `NVIDIA-Workbench` WSL distribution from the nearly full
Windows `C:` drive to the local `K:` Development NVMe without changing the
Linux filesystem layout, Docker bind-mount paths, or AI service configuration.

## Current State

- `C:` is a 2 TB NVMe with approximately 30 GiB free.
- The live Workbench VHDX is approximately 626 GiB at
  `C:\Users\bsmit\AppData\Local\NVIDIA Corporation\AI Workbench Distro\ext4.vhdx`.
- `K:` is a 4 TB NVMe with approximately 3.19 TB free and is approved for the
  live Workbench distribution.
- Docker Desktop stores a separate approximately 580 GiB VHDX on `C:`. Moving
  or cleaning Docker is explicitly deferred until Workbench is verified.
- A stopped-state Workbench recovery VHDX exists on `J:`. Neither recovery
  image on `J:` is deleted or modified during this migration.
- The prior read-only `e2fsck` completed successfully with no bad blocks, and
  the distribution currently starts and accepts writes.

## Selected Architecture

Use WSL 2.5.10's native distribution relocation command:

```powershell
wsl.exe --manage NVIDIA-Workbench --move K:\WSL\NVIDIA-Workbench
```

The entire Linux filesystem moves as one VHDX. Paths inside Linux remain
unchanged, including `/home/workbench/ai-os`, so Compose bind mounts and
LibreChat configuration do not require edits.

## Safety and Rollback

1. Record the running Docker container names and confirm the stopped-state
   recovery VHDX exists before downtime.
2. Stop the running containers gracefully, stop Docker Desktop, and shut down
   WSL before relocation.
3. Do not use `wsl --unregister`, manually move an active VHDX, or delete the
   original/recovery files.
4. If native relocation fails, inspect the registered distro location and
   filesystem state before attempting any rollback.
5. If the moved distro cannot start, retain both the moved VHDX and the `J:`
   recovery VHDX. Any destructive unregister/import recovery requires a new
   explicit approval.

## Verification Contract

The migration is successful only if all of the following are true:

- WSL reports `NVIDIA-Workbench` as version 2 and it starts as `workbench`.
- The registered distribution base path and VHDX reside under
  `K:\WSL\NVIDIA-Workbench`.
- `/home/workbench/ai-os` exists and a temporary write/delete check succeeds.
- The old Workbench VHDX no longer consumes its previous space on `C:`.
- Docker Desktop starts and all containers that were running before downtime
  are running again.
- LibreChat and LiteLLM respond successfully over HTTP.
- No recovery VHDX on `J:` has been changed or removed.

## Deferred Work

- Audit and prune unused Docker images, volumes, and build cache.
- Compact or relocate Docker Desktop's disk image.
- Create TrueNAS datasets and SMB shares for critical backup and replaceable
  archive data.
- Copy and checksum the verified recovery VHDX to the mirrored TrueNAS
  `backup` pool before removing any local recovery copy.
