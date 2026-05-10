"""Per-tool capability gates.

Tools call these checks at the top of each invocation. Violations
raise PermissionDenied, which propagates to the agent run and is
surfaced as a 403 by the orchestrator.

This module is intentionally minimal — building blocks only. Real
tools (web_fetch, read_inbox, calendar) join the registry in a
follow-up commit and use these checks.
"""
from __future__ import annotations

from pathlib import Path
from urllib.parse import urlparse


class PermissionDenied(PermissionError):
    """Raised when a tool invocation violates its declared gate."""


def path_under(prefix: str | Path):
    """Require a filesystem path to be under `prefix` (after symlink resolution)."""
    base = Path(prefix).resolve()

    def _check(path: str | Path) -> None:
        p = Path(path).resolve()
        try:
            p.relative_to(base)
        except ValueError:
            raise PermissionDenied(
                f"path {p} is outside allowed base {base}"
            )

    return _check


def host_in(allowed: list[str]):
    """Require a URL's hostname to be in `allowed`."""
    allowed_lower = [h.lower() for h in allowed]

    def _check(url: str) -> None:
        host = (urlparse(url).hostname or "").lower()
        if host not in allowed_lower:
            raise PermissionDenied(
                f"host {host!r} is not in allowlist {allowed_lower!r}"
            )

    return _check


def scheme_in(allowed: list[str]):
    """Require a URL's scheme to be in `allowed` (e.g. ['https'])."""
    allowed_lower = [s.lower() for s in allowed]

    def _check(url: str) -> None:
        scheme = (urlparse(url).scheme or "").lower()
        if scheme not in allowed_lower:
            raise PermissionDenied(
                f"scheme {scheme!r} is not in allowlist {allowed_lower!r}"
            )

    return _check
