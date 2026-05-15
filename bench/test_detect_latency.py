"""Florence-2 detection latency: caption + OD via orchestrator."""
from io import BytesIO

import pytest
import requests
from PIL import Image

from conftest import ORCH


@pytest.fixture(scope="module")
def test_image():
    buf = BytesIO()
    img = Image.new("RGB", (512, 512), color=(180, 100, 60))
    img.save(buf, format="JPEG")
    buf.seek(0)
    return buf.getvalue()


def _post_detect(image_bytes: bytes, task: str, text_input: str = ""):
    files = {"image": ("test.jpg", image_bytes, "image/jpeg")}
    data = {"task": task}
    if text_input:
        data["text_input"] = text_input
    return requests.post(f"{ORCH}/v1/detect", files=files, data=data, timeout=60)


def test_detect_caption(time_it, test_image):
    r, dt_ms = time_it(
        "detect.caption",
        lambda: _post_detect(test_image, "caption"),
    )
    assert r.status_code == 200, r.text[:200]
    assert dt_ms < 5000, f"caption > 5s ({dt_ms:.0f}ms)"


def test_detect_od(time_it, test_image):
    r, dt_ms = time_it(
        "detect.od",
        lambda: _post_detect(test_image, "od"),
    )
    assert r.status_code == 200
    assert dt_ms < 5000, f"OD > 5s ({dt_ms:.0f}ms)"


def test_detect_ocr(time_it, test_image):
    r, dt_ms = time_it(
        "detect.ocr",
        lambda: _post_detect(test_image, "ocr"),
    )
    assert r.status_code == 200
    assert dt_ms < 5000, f"OCR > 5s ({dt_ms:.0f}ms)"
