#!/usr/bin/env python3
"""
PreToolUse hook for the Edit / Write / NotebookEdit tools.

Blocks writes to paths the project considers protected (secrets, runtime
state, model caches, etc.). Fails open on any internal error.
"""
from __future__ import annotations

import json
import re
import sys

ALLOWED_OVERRIDES: list[str] = [
    r"(^|/)\.env\.example$",         # the template is fine
    r"(^|/)\.claude/",               # this hook system itself
]

PROTECTED_PATH_PATTERNS: list[tuple[str, str]] = [
    (r"(^|/)\.env($|/)",             "writes to .env blocked — rotate keys, then edit manually if intended"),
    (r"(^|/)\.env\.[^/]+$",          "writes to .env.* blocked (only .env.example is allowed)"),
    (r"(^|/)secrets/",               "writes into secrets/ blocked — use sops or manual edit"),
    (r"(^|/)data/",                  "writes into data/ (runtime state) blocked"),
    (r"(^|/)models/",                "writes into models/ blocked"),
    (r"(^|/)hf-cache/",              "writes into hf-cache/ blocked"),
    (r"(^|/)\.git/",                 "writes into .git/ blocked"),
    (r"(^|/)traefik/acme\.json$",    "writes to traefik/acme.json (LE account key) blocked"),
    (r"(^|/)archive/",               "writes into archive/ blocked — these are quarantined files"),
]


def block(reason: str, path: str) -> None:
    sys.stderr.write(f"[ai-os safety hook] BLOCKED: {reason}\n  path: {path}\n")
    sys.exit(2)


def main() -> None:
    try:
        data = json.load(sys.stdin)
    except Exception:
        sys.exit(0)

    fp = (data.get("tool_input") or {}).get("file_path", "")
    if not fp:
        sys.exit(0)

    norm = fp.replace("\\", "/")

    for pat in ALLOWED_OVERRIDES:
        if re.search(pat, norm):
            sys.exit(0)

    for pattern, reason in PROTECTED_PATH_PATTERNS:
        if re.search(pattern, norm):
            block(reason, fp)

    sys.exit(0)


if __name__ == "__main__":
    main()
