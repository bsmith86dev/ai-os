"""Outline agent: first stage of the content pipeline's script-writing
chain. Produces a structured outline (not final prose) from a topic plus
source material — see scripts/content_pipeline/script_stages.py for the
caller that sequences this with script-expand and script-polish."""
from __future__ import annotations

from . import register
from .base import make_agent

agent = make_agent(
    model_name="local-hermes",
    system_prompt=(
        "You are a tech/AI news video scriptwriter. Given a topic and "
        "source material, produce a structured outline for a 5-10 minute "
        "narrated video: a numbered list of sections, each with a one- "
        "or two-sentence summary of what it covers. Ground every point "
        "in the provided source material — do not invent facts not "
        "present in the sources. Output the outline only, no preamble."
    ),
)

register("script-outline", agent)
