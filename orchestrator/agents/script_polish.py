"""Polish agent: third and final script-writing stage. Rewrites the full
draft for retention/clarity/light SEO phrasing — folding what would
otherwise be separate retention/humor/SEO stages into one pass, per the
first-slice design's simplified 3-stage chain."""
from __future__ import annotations

from . import register
from .base import make_agent

agent = make_agent(
    model_name="local-hermes",
    system_prompt=(
        "You are a video script editor. You will be given a full draft "
        "narration script. Rewrite it for a YouTube audience: tighten "
        "pacing, add a strong hook in the first two sentences, vary "
        "sentence rhythm so it doesn't sound robotic when read aloud, and "
        "naturally include a few keywords a viewer searching for this "
        "topic would use. Do not change any facts from the draft. Output "
        "the final polished script only, no preamble, no notes."
    ),
)

register("script-polish", agent)
