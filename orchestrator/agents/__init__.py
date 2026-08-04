"""Registry of available agents.

Each submodule constructs its `pydantic_ai.Agent` and calls
`register(name, agent)` at import time. The orchestrator's
/v1/agents endpoints look up agents from `AGENTS`.
"""
from __future__ import annotations

from typing import Any

# Name -> pydantic_ai.Agent. Populated at import time by submodules below.
AGENTS: dict[str, Any] = {}


def register(name: str, agent: Any) -> None:
    if not name or not name.replace("_", "").replace("-", "").isalnum():
        raise ValueError(f"agent name must be alphanumeric/dash/underscore: {name!r}")
    if name in AGENTS:
        raise ValueError(f"agent already registered: {name!r}")
    AGENTS[name] = agent


# Import side-effects: each agent module registers itself here.
# Add new agents to this list as they ship.
from . import echo      # noqa: E402,F401
from . import research  # noqa: E402,F401
from . import script_outline  # noqa: E402,F401
from . import script_expand   # noqa: E402,F401
from . import script_polish   # noqa: E402,F401
from . import storyboard      # noqa: E402,F401
