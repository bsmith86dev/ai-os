"""Expand agent: second stage of the script-writing chain. Turns an
outline into full narration-ready prose."""
from __future__ import annotations

from . import register
from .base import make_agent

agent = make_agent(
    model_name="local-hermes",
    system_prompt=(
        "You are a tech/AI news video scriptwriter. You will be given an "
        "outline and the original source material. Expand the outline "
        "into a complete, natural-sounding narration script meant to be "
        "read aloud by a text-to-speech voice — full sentences, no bullet "
        "points, no stage directions, no scene markers. Stay grounded in "
        "the source material. Output the full script only, no preamble."
    ),
)

register("script-expand", agent)
