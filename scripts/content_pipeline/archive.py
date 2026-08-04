"""Archive a finished run's work directory to a NAS over SSH/rsync.

Single-purpose: transfer only. The caller decides whether/when to delete
the local work_dir — this module never deletes anything itself.

Opt-in, local-first: every call site that uses this module must first
check that NAS_HOST is set; this module itself has no defaults that make
a NAS a hard requirement (matching this repo's OPENAI_API_KEY/
ANTHROPIC_API_KEY "optional external dependency" pattern — see CLAUDE.md).

Key-based SSH only: no password auth, no credential prompting. The
optional identity file path is the only "secret-adjacent" value this
module ever touches, and it's never logged — only host/user/path (not
secrets) are safe to print.
"""
from __future__ import annotations

import shlex
import subprocess
from pathlib import Path

_RSYNC_TIMEOUT_SECONDS = 600


def archive_work_dir(
    work_dir: Path,
    run_id: str,
    *,
    nas_host: str,
    nas_ssh_user: str,
    nas_archive_path: str,
    nas_ssh_identity_file: str | None = None,
) -> bool:
    """rsync `work_dir`'s contents to
    `{nas_ssh_user}@{nas_host}:{nas_archive_path}/{run_id}/` over SSH.

    Returns True on success (rsync exit code 0), False on any failure --
    a non-zero exit code, a timeout, or an exception raised just trying to
    invoke rsync at all (e.g. `FileNotFoundError` when the `rsync` binary
    isn't on PATH, or a `PermissionError` invoking it) — never raises,
    never deletes anything.
    """
    ssh_cmd = "ssh"
    if nas_ssh_identity_file:
        ssh_cmd += f" -i {shlex.quote(str(nas_ssh_identity_file))}"

    # Trailing slashes on both source and destination: rsync copies the
    # *contents* of work_dir into a new {run_id}/ directory on the NAS,
    # rather than nesting work_dir's own directory name inside it.
    source = f"{work_dir}/"
    destination = f"{nas_ssh_user}@{nas_host}:{nas_archive_path}/{run_id}/"
    cmd = ["rsync", "-az", "-e", ssh_cmd, source, destination]

    try:
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=_RSYNC_TIMEOUT_SECONDS)
    except (subprocess.SubprocessError, OSError):
        # subprocess.SubprocessError covers TimeoutExpired and other
        # subprocess-specific failures; OSError covers everything that can
        # go wrong just trying to exec `rsync` (FileNotFoundError when the
        # binary is missing, PermissionError, etc.). Any of these means
        # rsync never actually ran -- treat it exactly like a non-zero
        # rsync exit code: a failed transfer, not a crash.
        return False

    return result.returncode == 0
