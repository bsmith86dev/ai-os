#!/usr/bin/env python3
"""
PreToolUse hook for the Bash tool.

Reads Claude Code's hook event JSON from stdin. Exits 0 to allow,
exits 2 to block (stderr is shown to the model).

Two responsibilities:
  1. Block obviously dangerous shell patterns.
  2. When the command is a `git commit`, scan the staged diff for
     secret-shaped strings and block if any are found.

Designed to fail open: any internal error returns 0 so a buggy
hook never holds the user hostage.
"""
from __future__ import annotations

import json
import re
import subprocess
import sys

# (regex, human-readable reason)
DANGER_PATTERNS: list[tuple[str, str]] = [
    (r"\brm\s+-[a-zA-Z]*r[a-zA-Z]*f[a-zA-Z]*\s+/(\s|$)",  "rm -rf / blocked"),
    (r"\brm\s+-[a-zA-Z]*r[a-zA-Z]*f[a-zA-Z]*\s+/\*",      "rm -rf /* blocked"),
    (r"\brm\s+-[a-zA-Z]*r[a-zA-Z]*f[a-zA-Z]*\s+~/?(\s|$)", "rm -rf ~ blocked"),
    (r"\brm\s+-[a-zA-Z]*r[a-zA-Z]*f[a-zA-Z]*\s+\$HOME(\s|/)", "rm -rf $HOME blocked"),
    (r"\bdd\s+if=.*\s+of=/dev/(sd[a-z]|nvme[0-9]|hd[a-z])", "dd to raw disk blocked"),
    (r"\bmkfs\.",                                           "mkfs blocked (formats a disk)"),
    (r":\(\)\s*\{\s*:\s*\|\s*:\s*&\s*\};\s*:",             "fork bomb blocked"),

    # Git destructive
    (r"\bgit\s+reset\s+--hard\b",                           "git reset --hard blocked — use git stash + checkout, or remove this guard if intentional"),
    (r"\bgit\s+push\s+(--force|-f|--force-with-lease)\s.*\b(main|master)\b", "force-push to main/master blocked"),
    (r"\bgit\s+clean\s+-[fxd]+\b",                          "git clean -fd blocked (untracked-file deletion)"),
    (r"\bgit\s+commit\s+(.*\s)?--no-verify\b",              "git commit --no-verify blocked"),
    (r"\bgit\s+commit\s+(.*\s)?--no-gpg-sign\b",            "git commit --no-gpg-sign blocked"),
    (r"\bgit\s+rebase\s+(-i|--interactive)\b",              "git rebase -i blocked (interactive — not supported)"),
    (r"\bgit\s+filter-branch\b",                            "git filter-branch blocked (history rewrite)"),
    (r"\bgit\s+update-ref\s+-d\s+HEAD\b",                   "git update-ref -d HEAD blocked"),

    # Writes that bypass Edit/Write tooling
    (r">\s*\.env(\s|$)",                                    ".env redirection blocked"),
    (r">\s*secrets/",                                       "writes into secrets/ blocked"),

    # Pipe-to-shell
    (r"curl\s+[^|]*\|\s*(sudo\s+)?(bash|sh|zsh|fish)\b",    "pipe-to-shell from curl blocked"),
    (r"wget\s+[^|]*-O\s*-\s*\|\s*(sudo\s+)?(bash|sh|zsh|fish)\b", "pipe-to-shell from wget blocked"),
]

# Tokens that strongly suggest a real secret in a diff.
SECRET_PATTERNS: list[tuple[str, str]] = [
    (r"sk-ant-api03-[A-Za-z0-9_-]{40,}",     "Anthropic API key"),
    (r"sk-proj-[A-Za-z0-9_-]{40,}",          "OpenAI project key"),
    (r"sk-[A-Za-z0-9]{40,}",                 "OpenAI API key"),
    (r"nvapi-[A-Za-z0-9_-]{40,}",            "NVIDIA NGC key"),
    (r"ghp_[A-Za-z0-9]{36,}",                "GitHub personal access token"),
    (r"ghs_[A-Za-z0-9]{36,}",                "GitHub server token"),
    (r"gho_[A-Za-z0-9]{36,}",                "GitHub OAuth token"),
    (r"xox[baprs]-[A-Za-z0-9-]{10,}",        "Slack token"),
    (r"AKIA[0-9A-Z]{16}",                    "AWS access key id"),
    (r"AIza[0-9A-Za-z_-]{35}",               "Google API key"),
    (r"-----BEGIN (RSA|EC|OPENSSH|DSA|PRIVATE) KEY-----", "private key block"),
]


def block(reason: str, *, hint: str | None = None) -> None:
    sys.stderr.write(f"[ai-os safety hook] BLOCKED: {reason}\n")
    if hint:
        sys.stderr.write(f"  hint: {hint}\n")
    sys.exit(2)


def scan_commit_for_secrets() -> None:
    """If we're about to git-commit, scan the cached diff for likely secrets."""
    try:
        diff = subprocess.run(
            ["git", "diff", "--cached", "--unified=0"],
            capture_output=True, text=True, timeout=10, check=False,
        ).stdout
    except Exception:
        return  # don't block on git failures
    if not diff:
        return
    for pattern, label in SECRET_PATTERNS:
        m = re.search(pattern, diff)
        if m:
            # Show a redacted sample (first 6 + last 4 chars) so the user can locate it
            tok = m.group(0)
            redacted = tok[:6] + "…" + tok[-4:] if len(tok) > 12 else tok[:3] + "…"
            block(
                f"staged content looks like a {label}: {redacted}",
                hint="remove the secret, add the file to .gitignore, then commit again",
            )


def main() -> None:
    try:
        data = json.load(sys.stdin)
    except Exception:
        sys.exit(0)

    cmd = (data.get("tool_input") or {}).get("command", "")
    if not cmd:
        sys.exit(0)

    for pattern, reason in DANGER_PATTERNS:
        if re.search(pattern, cmd):
            block(reason)

    # Commit-time secret scan
    if re.search(r"\bgit\s+commit\b", cmd):
        scan_commit_for_secrets()

    sys.exit(0)


if __name__ == "__main__":
    main()
