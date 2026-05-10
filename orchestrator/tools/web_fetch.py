"""Web fetch tool for research-style agents.

Constraints (enforced via permissions.py):
  - https only — no http, file://, ftp://, etc.
  - hostname must be in ALLOWED_HOSTS
  - body capped at MAX_BODY_BYTES so a single fetch can't bury the
    LLM's context window or the orchestrator process

Override the allowlist by passing your own check to a wrapper if a
specific agent needs different sites. Don't widen ALLOWED_HOSTS
casually — every entry is reachable from any agent that adopts this tool.
"""
from __future__ import annotations

import requests

from permissions import host_in, scheme_in

ALLOWED_HOSTS = [
    # Reference docs
    "en.wikipedia.org",
    "en.wiktionary.org",
    "developer.mozilla.org",
    "docs.python.org",
    "docs.rs",
    # Research papers
    "arxiv.org",
    # Source code
    "github.com",
    "raw.githubusercontent.com",
    # Standards
    "www.rfc-editor.org",
    "datatracker.ietf.org",
]
MAX_BODY_BYTES = 200_000  # ~200 KB is plenty for one page; trims tail otherwise

_check_https = scheme_in(["https"])
_check_host = host_in(ALLOWED_HOSTS)


def web_fetch(url: str) -> str:
    """Fetch the contents of an HTTPS URL on the host allowlist.

    Returns the response body as text, truncated to ~200 KB. Raises
    PermissionDenied if the URL violates the allowlist; raises
    requests.HTTPError on non-2xx responses.
    """
    _check_https(url)
    _check_host(url)

    r = requests.get(
        url,
        timeout=15,
        headers={"User-Agent": "ai-os/research-agent (local; +https://github.com/)"},
        allow_redirects=True,
    )
    r.raise_for_status()
    body = r.content[:MAX_BODY_BYTES]
    return body.decode("utf-8", errors="replace")
