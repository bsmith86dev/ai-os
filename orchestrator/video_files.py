"""Resolve only canonical, provenance-verified final videos for download."""

from __future__ import annotations

import ipaddress
import hashlib
import uuid
from pathlib import Path, PurePosixPath
from urllib.parse import urlsplit

from image_files import ImageFileUnavailable, OpenedMedia, _open_relative_file


MANIFEST_LABEL = "ai-os.local.video"
HOST_VERIFIED_VIDEO_PREFIX = PurePosixPath(
    "data/video/verified"
)


class VideoFileUnavailable(RuntimeError):
    """The requested job has no safely publishable video."""


def _value(value):
    return getattr(value, "value", value)


def canonical_video_filename(job_id: str) -> str:
    try:
        parsed = uuid.UUID(job_id)
    except (AttributeError, TypeError, ValueError) as exc:
        raise VideoFileUnavailable("video is unavailable") from exc
    canonical = str(parsed)
    if parsed.version != 4 or canonical != job_id:
        raise VideoFileUnavailable("video is unavailable")
    return f"aios_video_{canonical}.mp4"


def canonical_download_url(job_id: str, base_url: str) -> str:
    parsed = urlsplit(base_url)
    hostname = parsed.hostname
    try:
        loopback = bool(hostname) and ipaddress.ip_address(hostname).is_loopback
    except ValueError:
        loopback = hostname == "localhost"
    if (
        parsed.scheme not in {"http", "https"}
        or not loopback
        or parsed.username is not None
        or parsed.password is not None
        or parsed.query
        or parsed.fragment
    ):
        raise VideoFileUnavailable("video download base must be loopback-only")
    return f"{base_url.rstrip('/')}/v1/jobs/{job_id}/video"


def resolve_verified_video(
    job_id: str,
    job,
    verified_root: str | Path,
    *,
    download_base_url: str = "http://127.0.0.1:8001",
) -> OpenedMedia:
    """Return a contained verified final without trusting result paths."""

    filename = canonical_video_filename(job_id)
    if job is None or getattr(job, "id", None) != job_id:
        raise VideoFileUnavailable("video is unavailable")
    if _value(getattr(job, "type", None)) != "video":
        raise VideoFileUnavailable("video is unavailable")
    if _value(getattr(job, "status", None)) != "done":
        raise VideoFileUnavailable("video is unavailable")

    result = getattr(job, "result", None)
    if not isinstance(result, dict):
        raise VideoFileUnavailable("video is unavailable")
    expected_host_path = str(HOST_VERIFIED_VIDEO_PREFIX / filename)
    expected_url = canonical_download_url(job_id, download_base_url)
    if result.get("files") != [filename]:
        raise VideoFileUnavailable("video is unavailable")
    if result.get("host_paths") != [expected_host_path]:
        raise VideoFileUnavailable("video is unavailable")
    if result.get("view_urls") != [expected_url]:
        raise VideoFileUnavailable("video is unavailable")
    if result.get("provenance") != {
        "embedded": True,
        "verified": True,
        "manifest_label": MANIFEST_LABEL,
    }:
        raise VideoFileUnavailable("video is unavailable")
    try:
        file, size = _open_relative_file(verified_root, (), filename)
    except ImageFileUnavailable as exc:
        raise VideoFileUnavailable("video is unavailable") from exc
    digest = hashlib.sha256()
    for chunk in iter(lambda: file.read(1024 * 1024), b""):
        digest.update(chunk)
    file.seek(0)
    if result.get("sha256") != digest.hexdigest():
        file.close()
        raise VideoFileUnavailable("video is unavailable")
    return OpenedMedia(file, filename, "video/mp4", size)
