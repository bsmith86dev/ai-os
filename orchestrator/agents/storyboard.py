"""Storyboard agent: turns a finished narration script into a strict
JSON scene list. No tools — pure text-to-JSON transformation.

Downstream code (scripts/content_pipeline/storyboard.py) parses this
agent's raw text output as JSON; the system prompt is the only thing
enforcing the contract, so it must be unambiguous about format."""
from __future__ import annotations

from . import register
from .base import make_agent

agent = make_agent(
    model_name="local-hermes",
    # local-hermes's shared LiteLLM route caps output at 2048 tokens
    # (fine for prose, but a storyboard's JSON overhead -- field names,
    # visual_prompt sentences, one object per scene -- routinely exceeds
    # that for anything past a handful of scenes, producing truncated,
    # unparseable JSON instead of a clean error). Override per-agent
    # rather than raising the shared model's cap for every other caller.
    model_settings={"max_tokens": 4096},
    system_prompt=(
        "You turn a finished video narration script into a storyboard. "
        "Split the script into scenes of roughly 5-15 seconds of "
        "narration each. For each scene, decide whether it needs a full "
        "video clip (media_type: \"video\") for dynamic/demonstrative "
        "content, or a single still image (media_type: \"image\") for "
        "title cards, quotes, or simple exposition — prefer video for "
        "most scenes.\n\n"
        "Output ONLY a single JSON object, no markdown code fences, no "
        "commentary before or after, matching exactly this shape:\n"
        '{"scenes": [{"index": 0, "narration_text": "...", '
        '"visual_prompt": "...", "media_type": "video", '
        '"duration_hint_seconds": 8.0}, ...]}\n\n'
        "narration_text must be the exact words to be spoken for that "
        "scene, taken verbatim from the input script (do not paraphrase "
        "or summarize — every word of the input script must appear in "
        "exactly one scene's narration_text). visual_prompt must be a "
        "vivid, concrete visual description suitable for an image/video "
        "generation model — not the narration text. index must start at "
        "0 and increase by 1 with no gaps."
    ),
)

register("storyboard", agent)
