"""Validation and normalization for API-side video job parameters."""

import secrets
from collections.abc import Mapping


VIDEO_PRESETS = frozenset({"fast", "quality"})
MAX_SEED = 2**32 - 1
_VIDEO_PARAMETERS = frozenset({"prompt", "preset", "seed"})


def normalize_video_params(
    params: Mapping[str, object],
) -> dict[str, object]:
    """Return a validated, normalized copy of video job parameters."""
    unsupported = sorted(set(params) - _VIDEO_PARAMETERS)
    if unsupported:
        raise ValueError(f"unsupported video parameter: {unsupported[0]}")

    prompt = params.get("prompt")
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("video prompt must be a non-empty string")

    preset = params.get("preset", "fast")
    if preset not in VIDEO_PRESETS:
        raise ValueError("video preset must be one of: fast, quality")

    if "seed" not in params:
        seed = secrets.randbelow(MAX_SEED + 1)
    else:
        seed = params["seed"]
    if type(seed) is not int or not 0 <= seed <= MAX_SEED:
        raise ValueError(
            f"video seed must be an integer between 0 and {MAX_SEED}"
        )

    return {"prompt": prompt, "preset": preset, "seed": seed}
