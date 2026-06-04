"""Factory for pydantic-ai agents wired to LiteLLM.

Every agent in this project goes through `make_agent(...)` so they all
share the same model gateway and auth story. The model name passed
here is a LiteLLM `model_list` entry from `litellm.config.yaml`
(local-llm / local-coder / local-vision / openai-pro / claude-pro).
"""
from __future__ import annotations

import os
from typing import Any

from pydantic_ai import Agent

# pydantic-ai renamed OpenAIModel -> OpenAIChatModel somewhere on the
# 0.x -> 1.x path. Try the new name first, fall back to the old.
try:
    from pydantic_ai.models.openai import OpenAIChatModel as _OpenAIModel  # type: ignore
except ImportError:  # pragma: no cover
    from pydantic_ai.models.openai import OpenAIModel as _OpenAIModel  # type: ignore
from pydantic_ai.providers.openai import OpenAIProvider


LITELLM_BASE = os.getenv("LITELLM_BASE", "http://ai-litellm:4000")
LITELLM_MASTER_KEY = os.getenv("LITELLM_MASTER_KEY", "")


def make_agent(
    model_name: str = "local-hermes",
    system_prompt: str = "",
    **kwargs: Any,
) -> Agent:
    """Build an agent that talks to LiteLLM via OpenAI compat.

    `kwargs` are forwarded to pydantic_ai.Agent so callers can pass
    `tools=[...]`, `deps_type=...`, etc. without this factory needing
    to track every pydantic-ai feature.
    """
    provider = OpenAIProvider(
        base_url=f"{LITELLM_BASE}/v1",
        # LiteLLM rejects empty Bearer tokens; use a placeholder when
        # auth is intentionally disabled.
        api_key=LITELLM_MASTER_KEY or "sk-no-auth",
    )
    model = _OpenAIModel(model_name, provider=provider)
    return Agent(model, system_prompt=system_prompt, **kwargs)
