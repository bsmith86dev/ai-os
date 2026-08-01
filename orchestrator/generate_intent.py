"""Conservative local intent inference for the unified generation route."""

import re
from typing import Literal


GenerateIntent = Literal["chat", "image", "video"]

_VIDEO_COMMAND = re.compile(
    r"^(?:animate\b|(?:make|create|generate|produce)\b.*\b"
    r"(?:video|animation|clip)\b)"
)
_IMAGE_VERB = re.compile(r"^(?:draw|paint|illustrate)\b")
_IMAGE_COMMAND = re.compile(
    r"^(?:make|create|generate|design|produce)\b.*\b"
    r"(?:image|picture|photo|illustration|logo|poster|wallpaper|artwork)\b"
)
_VIDEO_SUBJECT = re.compile(r"^(?:an?\s+)?(?:video|animation|clip)\s+of\b")
_IMAGE_SUBJECT = re.compile(
    r"^(?:an?\s+)?(?:image|picture|photo|illustration)\s+of\b"
)


def classify_generate_intent(prompt: str) -> GenerateIntent:
    """Return a generation intent without starting a model or service.

    Only command-shaped image/video prompts opt into media generation.
    Everything ambiguous defaults to chat so incidental media words cannot
    silently enqueue a heavy GPU job.
    """
    text = " ".join(prompt.lower().split())
    if not text:
        return "chat"
    if _VIDEO_COMMAND.match(text) or _VIDEO_SUBJECT.match(text):
        return "video"
    if (
        _IMAGE_VERB.match(text)
        or _IMAGE_COMMAND.match(text)
        or _IMAGE_SUBJECT.match(text)
    ):
        return "image"
    return "chat"
