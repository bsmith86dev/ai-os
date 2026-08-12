"""Safe image result serving through the loopback orchestrator."""

import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "orchestrator")]

from orchestrator.image_files import ImageFileUnavailable, open_image_output
from tests.hermetic_orchestrator import load_hermetic_orchestrator_main


main = load_hermetic_orchestrator_main()
PNG_BYTES = b"\x89PNG\r\n\x1a\n" + b"fake-but-signed-payload"


def test_open_image_output_pins_a_regular_image_fd(tmp_path):
    image = tmp_path / "clip" / "image.png"
    image.parent.mkdir()
    image.write_bytes(PNG_BYTES)

    opened = open_image_output(tmp_path, "image.png", "clip", "output")
    image.unlink()
    try:
        assert opened.file.read() == PNG_BYTES
        assert opened.media_type == "image/png"
    finally:
        opened.close()


@pytest.mark.parametrize(
    ("filename", "subfolder", "kind"),
    [
        ("image.png", "../private", "output"),
        ("image.png", r"bad\\path", "output"),
        ("C:image.png", "", "output"),
        ("image.png", "line\nbreak", "output"),
        ("raw.mp4", "", "output"),
        ("image.png", "ViDeO", "output"),
        ("image.png", "", "temp"),
    ],
)
def test_image_resolver_rejects_unsafe_or_video_requests(
    tmp_path, filename, subfolder, kind
):
    with pytest.raises(ImageFileUnavailable):
        open_image_output(tmp_path, filename, subfolder, kind)


def test_image_resolver_rejects_symlink(tmp_path):
    outside = tmp_path.parent / "outside-image.png"
    outside.write_bytes(b"outside")
    (tmp_path / "link.png").symlink_to(outside)
    with pytest.raises(ImageFileUnavailable):
        open_image_output(tmp_path, "link.png", "", "output")


def test_image_view_endpoint_streams_from_orchestrator(monkeypatch, tmp_path):
    image = tmp_path / "image.png"
    image.write_bytes(b"png-data")
    monkeypatch.setattr(main, "COMFY_IMAGE_OUTPUT_DIR", tmp_path)
    client = TestClient(main.app, raise_server_exceptions=False)

    response = client.get(
        "/v1/images/view",
        params={"filename": "image.png", "subfolder": "", "type": "output"},
    )

    assert response.status_code == 404
    assert response.content != b"png-data"


def test_image_resolver_rejects_extension_spoofed_bytes(tmp_path):
    (tmp_path / "fake.png").write_bytes(b"not a png")
    with pytest.raises(ImageFileUnavailable):
        open_image_output(tmp_path, "fake.png", "", "output")
