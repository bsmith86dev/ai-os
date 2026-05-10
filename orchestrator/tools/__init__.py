"""Tool registry for orchestrator agents.

Tools are plain Python functions with type hints; pydantic-ai consumes
them via Agent(tools=[...]). This package keeps each tool in its own
module so permission gates, allowlists, and tests stay co-located with
the code they protect.

Backward-compat: `from tools import generate_image` keeps working
because we re-export it here. Existing callers (orchestrator/main.py)
do not need to change.
"""
from __future__ import annotations

from .imagegen import generate_image
from .web_fetch import web_fetch

__all__ = ["generate_image", "web_fetch"]
