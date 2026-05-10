"""Echo agent — minimal smoke-test that proves the framework is wired.

This agent has no tools. It just runs the user input through the LLM
with an instruction to echo it back. Useful as the first /v1/agents/run
target while iterating on the framework.
"""
from __future__ import annotations

from . import register
from .base import make_agent

agent = make_agent(
    model_name="local-llm",
    system_prompt=(
        "You are an echo assistant. Repeat the user's message back to "
        "them verbatim, without any commentary, framing, or paraphrase."
    ),
)

register("echo", agent)
