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
    "scripts/video-status",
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
