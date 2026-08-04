"""NAS archival stage: rsync a finished run's work dir to a NAS over SSH,
via faked subprocess calls -- no real network/SSH in the automated suite."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from content_pipeline import archive  # noqa: E402


def test_archive_work_dir_success_builds_correct_rsync_command(monkeypatch, tmp_path):
    calls = []

    def fake_run(cmd, capture_output, text, timeout):
        calls.append((cmd, timeout))
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(archive.subprocess, "run", fake_run)
    work_dir = tmp_path / "work" / "run-123"
    work_dir.mkdir(parents=True)

    ok = archive.archive_work_dir(
        work_dir, "run-123",
        nas_host="10.0.20.5", nas_ssh_user="root", nas_archive_path="/mnt/archive/techinb",
    )

    assert ok is True
    assert len(calls) == 1
    cmd, timeout = calls[0]
    assert cmd[0] == "rsync"
    assert "-az" in cmd
    assert cmd[cmd.index("-e") + 1] == "ssh"
    # Source has a trailing slash (copy contents, not the dir itself)...
    source = f"{work_dir}/"
    assert source in cmd
    # ...and so does the destination, so rsync creates a new run_id/ dir
    # on the NAS rather than nesting work_dir's own name inside it.
    destination = "root@10.0.20.5:/mnt/archive/techinb/run-123/"
    assert destination in cmd
    assert timeout == 600


def test_archive_work_dir_failure_returns_false(monkeypatch, tmp_path):
    def fake_run(cmd, capture_output, text, timeout):
        return SimpleNamespace(returncode=1, stdout="", stderr="rsync: connection refused")

    monkeypatch.setattr(archive.subprocess, "run", fake_run)
    work_dir = tmp_path / "work" / "run-123"
    work_dir.mkdir(parents=True)

    ok = archive.archive_work_dir(
        work_dir, "run-123",
        nas_host="10.0.20.5", nas_ssh_user="root", nas_archive_path="/mnt/archive/techinb",
    )

    assert ok is False
    # archive_work_dir is transfer-only -- it must never delete anything,
    # so the (fake, but real-on-disk) work_dir must still exist.
    assert work_dir.exists()


def test_archive_work_dir_missing_rsync_binary_returns_false_and_does_not_raise(monkeypatch, tmp_path):
    """Item 1: a missing `rsync` binary must not crash the caller. A real
    subprocess.run() call raises FileNotFoundError (an OSError subclass)
    when the executable isn't on PATH -- archive_work_dir must catch that
    exactly like a non-zero rsync exit code, not let it propagate."""
    def fake_run(cmd, capture_output, text, timeout):
        raise FileNotFoundError("[Errno 2] No such file or directory: 'rsync'")

    monkeypatch.setattr(archive.subprocess, "run", fake_run)
    work_dir = tmp_path / "work" / "run-123"
    work_dir.mkdir(parents=True)

    ok = archive.archive_work_dir(
        work_dir, "run-123",
        nas_host="10.0.20.5", nas_ssh_user="root", nas_archive_path="/mnt/archive/techinb",
    )

    assert ok is False
    assert work_dir.exists()


def test_archive_work_dir_permission_error_returns_false_and_does_not_raise(monkeypatch, tmp_path):
    """Sibling case: permission denied invoking rsync (also an OSError
    subclass) must be handled the same way as a missing binary."""
    def fake_run(cmd, capture_output, text, timeout):
        raise PermissionError("[Errno 13] Permission denied")

    monkeypatch.setattr(archive.subprocess, "run", fake_run)
    work_dir = tmp_path / "work" / "run-123"
    work_dir.mkdir(parents=True)

    ok = archive.archive_work_dir(
        work_dir, "run-123",
        nas_host="10.0.20.5", nas_ssh_user="root", nas_archive_path="/mnt/archive/techinb",
    )

    assert ok is False
    assert work_dir.exists()


def test_archive_work_dir_timeout_returns_false_and_does_not_raise(monkeypatch, tmp_path):
    def fake_run(cmd, capture_output, text, timeout):
        raise subprocess.TimeoutExpired(cmd=cmd, timeout=timeout)

    monkeypatch.setattr(archive.subprocess, "run", fake_run)
    work_dir = tmp_path / "work" / "run-123"
    work_dir.mkdir(parents=True)

    ok = archive.archive_work_dir(
        work_dir, "run-123",
        nas_host="10.0.20.5", nas_ssh_user="root", nas_archive_path="/mnt/archive/techinb",
    )

    assert ok is False
    assert work_dir.exists()


def test_archive_work_dir_with_identity_file_adds_dash_i(monkeypatch, tmp_path):
    calls = []

    def fake_run(cmd, capture_output, text, timeout):
        calls.append(cmd)
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(archive.subprocess, "run", fake_run)
    work_dir = tmp_path / "work" / "run-123"
    work_dir.mkdir(parents=True)

    ok = archive.archive_work_dir(
        work_dir, "run-123",
        nas_host="10.0.20.5", nas_ssh_user="root", nas_archive_path="/mnt/archive/techinb",
        nas_ssh_identity_file="/home/user/.ssh/nas_key",
    )

    assert ok is True
    cmd = calls[0]
    ssh_arg = cmd[cmd.index("-e") + 1]
    assert ssh_arg == "ssh -i /home/user/.ssh/nas_key"


def test_archive_work_dir_quotes_identity_file_with_spaces(monkeypatch, tmp_path):
    calls = []

    def fake_run(cmd, capture_output, text, timeout):
        calls.append(cmd)
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(archive.subprocess, "run", fake_run)
    work_dir = tmp_path / "work" / "run-123"
    work_dir.mkdir(parents=True)

    archive.archive_work_dir(
        work_dir, "run-123",
        nas_host="10.0.20.5", nas_ssh_user="root", nas_archive_path="/mnt/archive/techinb",
        nas_ssh_identity_file="/home/user/my keys/nas_key",
    )

    cmd = calls[0]
    ssh_arg = cmd[cmd.index("-e") + 1]
    assert "'/home/user/my keys/nas_key'" in ssh_arg
