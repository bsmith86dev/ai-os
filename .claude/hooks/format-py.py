#!/usr/bin/env python3
"""
PostToolUse hook: runs `ruff check --fix` on Python files just edited.
No-op if ruff isn't installed. Never blocks; always exits 0.
"""
from __future__ import annotations

import json
import shutil
import subprocess
import sys


def main() -> None:
    try:
        data = json.load(sys.stdin)
    except Exception:
        sys.exit(0)

    fp = (data.get("tool_input") or {}).get("file_path", "")
    if not fp.endswith(".py"):
        sys.exit(0)

    if not shutil.which("ruff"):
        sys.exit(0)  # silent no-op when ruff isn't on PATH

    try:
        subprocess.run(
            ["ruff", "check", "--fix", "--quiet", fp],
            timeout=10,
            check=False,
        )
    except Exception:
        pass

    sys.exit(0)


if __name__ == "__main__":
    main()
