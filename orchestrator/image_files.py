"""Descriptor-pinned access to trusted ComfyUI image outputs."""

from __future__ import annotations

import os
import stat
from dataclasses import dataclass
from pathlib import Path


IMAGE_MEDIA_TYPES = {
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".webp": "image/webp",
    ".gif": "image/gif",
}

_PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
_JPEG_SIGNATURE = b"\xff\xd8\xff"
_GIF_SIGNATURES = (b"GIF87a", b"GIF89a")


def _signature_matches(suffix: str, header: bytes) -> bool:
    if suffix == ".png":
        return header.startswith(_PNG_SIGNATURE)
    if suffix in (".jpg", ".jpeg"):
        return header.startswith(_JPEG_SIGNATURE)
    if suffix == ".gif":
        return header.startswith(_GIF_SIGNATURES)
    if suffix == ".webp":
        return header[:4] == b"RIFF" and header[8:12] == b"WEBP"
    return False


class ImageFileUnavailable(RuntimeError):
    pass


@dataclass
class OpenedMedia:
    file: object
    filename: str
    media_type: str
    size: int

    def close(self):
        self.file.close()


def _safe_component(value: str) -> bool:
    return (
        isinstance(value, str)
        and bool(value)
        and value not in {".", ".."}
        and not any(separator in value for separator in ("/", "\\", ":"))
        and not any(ord(character) < 32 or ord(character) == 127 for character in value)
    )


def _open_relative_file(root: str | Path, parts: tuple[str, ...], filename: str):
    if not _safe_component(filename) or any(not _safe_component(p) for p in parts):
        raise ImageFileUnavailable("media is unavailable")
    root_fd = None
    directory_fd = None
    try:
        root_fd = os.open(root, os.O_RDONLY | os.O_DIRECTORY | os.O_CLOEXEC)
        directory_fd = root_fd
        for component in parts:
            next_fd = os.open(
                component,
                os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC,
                dir_fd=directory_fd,
            )
            if directory_fd != root_fd:
                os.close(directory_fd)
            directory_fd = next_fd
        fd = os.open(
            filename,
            os.O_RDONLY | os.O_NOFOLLOW | os.O_CLOEXEC,
            dir_fd=directory_fd,
        )
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode) or info.st_size <= 0:
            os.close(fd)
            raise ImageFileUnavailable("media is unavailable")
        return os.fdopen(fd, "rb", closefd=True), info.st_size
    except (OSError, ValueError) as exc:
        raise ImageFileUnavailable("media is unavailable") from exc
    finally:
        if directory_fd is not None and directory_fd != root_fd:
            os.close(directory_fd)
        if root_fd is not None:
            os.close(root_fd)


def open_image_output(root, filename: str, subfolder: str, output_type: str) -> OpenedMedia:
    if output_type != "output" or not isinstance(subfolder, str):
        raise ImageFileUnavailable("image is unavailable")
    suffix = Path(filename).suffix.lower() if isinstance(filename, str) else ""
    if suffix not in IMAGE_MEDIA_TYPES:
        raise ImageFileUnavailable("image is unavailable")
    parts = tuple(subfolder.split("/")) if subfolder else ()
    if any(part.casefold() == "video" for part in parts):
        raise ImageFileUnavailable("image is unavailable")
    file, size = _open_relative_file(root, parts, filename)
    header = file.read(16)
    file.seek(0)
    if not _signature_matches(suffix, header):
        file.close()
        raise ImageFileUnavailable("image is unavailable")
    return OpenedMedia(file, filename, IMAGE_MEDIA_TYPES[suffix], size)
