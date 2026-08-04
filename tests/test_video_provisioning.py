"""Explicit, non-destructive verification for video model/signing provisioning.

These tests run the real scripts as subprocesses against temporary roots and
a local fixture HTTP server. They never contact Hugging Face, never touch
`data/`, `models/`, or `secrets/`, and never require a GPU.
"""

import hashlib
import json
import os
import re
import shutil
import socketserver
import stat
import subprocess
import sys
import threading
from http.server import SimpleHTTPRequestHandler
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
PROVISION_SCRIPT = REPO_ROOT / "scripts" / "provision-video-models"
INIT_C2PA_SCRIPT = REPO_ROOT / "scripts" / "init-c2pa"
MANIFEST_PATH = REPO_ROOT / "services" / "comfyui" / "video-models.json"

BASH = shutil.which("bash")


def run(script, args, *, env_overrides=None, path_override=None):
    env = dict(os.environ)
    if path_override is not None:
        env["PATH"] = path_override
    if env_overrides:
        env.update(env_overrides)
    return subprocess.run(
        [BASH, str(script), *args],
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
    )


# ----------------------------------------------------------------------
# Range-aware fixture HTTP server (stdlib http.server ignores Range
# headers, so a minimal handler is needed to exercise resume behavior).
# ----------------------------------------------------------------------


class _RangeHandler(SimpleHTTPRequestHandler):
    def do_GET(self):
        path = self.translate_path(self.path)
        if not os.path.isfile(path):
            self.send_error(404)
            return
        size = os.path.getsize(path)
        range_header = self.headers.get("Range")
        start, end, status = 0, size - 1, 200
        match = re.match(r"bytes=(\d+)-(\d*)", range_header or "")
        if match:
            start = int(match.group(1))
            end = int(match.group(2)) if match.group(2) else size - 1
            status = 206
        length = end - start + 1
        self.send_response(status)
        self.send_header("Content-Type", "application/octet-stream")
        self.send_header("Content-Length", str(length))
        if status == 206:
            self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
        self.send_header("Accept-Ranges", "bytes")
        self.end_headers()
        with open(path, "rb") as fh:
            fh.seek(start)
            self.wfile.write(fh.read(length))

    def log_message(self, fmt, *args):
        pass


def _serve(directory, handler_class):
    class _Handler(handler_class):
        def translate_path(self, path):
            path = super().translate_path(path)
            rel = os.path.relpath(path, os.getcwd())
            return os.path.join(str(directory), rel)

    httpd = socketserver.TCPServer(("127.0.0.1", 0), _Handler)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    return httpd


@pytest.fixture
def fixture_server(tmp_path):
    source_root = tmp_path / "fixture-src"
    source_root.mkdir()
    httpd = _serve(source_root, _RangeHandler)
    try:
        port = httpd.server_address[1]
        yield source_root, f"http://127.0.0.1:{port}"
    finally:
        httpd.shutdown()
        httpd.server_close()


def _put_fixture_artifact(source_root, repo, revision, source, content: bytes):
    target = source_root / repo / "resolve" / revision / source
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(content)
    return len(content), hashlib.sha256(content).hexdigest()


def _write_manifest(path, artifacts):
    path.write_text(json.dumps({"artifacts": artifacts}), encoding="utf-8")


# ----------------------------------------------------------------------
# Manifest data: the real, pinned production manifest.
# ----------------------------------------------------------------------


def _load_manifest():
    return json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))


def test_manifest_has_exactly_the_five_approved_artifacts():
    manifest = _load_manifest()
    ids = sorted(a["id"] for a in manifest["artifacts"])
    assert ids == [
        "fast-diffusion",
        "fast-vae",
        "quality-diffusion",
        "quality-vae",
        "shared-text-encoder",
    ]


@pytest.mark.parametrize(
    ("artifact_id", "destination", "repo", "revision", "source", "size", "sha256"),
    [
        (
            "shared-text-encoder",
            "text_encoders/umt5_xxl_fp8_e4m3fn_scaled.safetensors",
            "Comfy-Org/Wan_2.1_ComfyUI_repackaged",
            "06e001fc51048fb03433a6fb25334de7836704a5",
            "split_files/text_encoders/umt5_xxl_fp8_e4m3fn_scaled.safetensors",
            6735906897,
            "c3355d30191f1f066b26d93fba017ae9809dce6c627dda5f6a66eaa651204f68",
        ),
        (
            "fast-diffusion",
            "diffusion_models/wan2.1_t2v_1.3B_fp16.safetensors",
            "Comfy-Org/Wan_2.1_ComfyUI_repackaged",
            "06e001fc51048fb03433a6fb25334de7836704a5",
            "split_files/diffusion_models/wan2.1_t2v_1.3B_fp16.safetensors",
            2838303560,
            "be531024cd9018cb5b48c40cfbb6a6191645b1c792eb8bf4f8c1c6e10f924dc5",
        ),
        (
            "fast-vae",
            "vae/wan_2.1_vae.safetensors",
            "Comfy-Org/Wan_2.1_ComfyUI_repackaged",
            "06e001fc51048fb03433a6fb25334de7836704a5",
            "split_files/vae/wan_2.1_vae.safetensors",
            253815318,
            "2fc39d31359a4b0a64f55876d8ff7fa8d780956ae2cb13463b0223e15148976b",
        ),
        (
            "quality-diffusion",
            "diffusion_models/wan2.2_ti2v_5B_fp16.safetensors",
            "Comfy-Org/Wan_2.2_ComfyUI_Repackaged",
            "fb1388adc906ab39ffc26ee40e96b22886b56bc4",
            "split_files/diffusion_models/wan2.2_ti2v_5B_fp16.safetensors",
            9999658848,
            "456f901338bd9eadbded3828b819109a9b68e8a525ca5cf8d0049a69fcfeca1e",
        ),
        (
            "quality-vae",
            "vae/wan2.2_vae.safetensors",
            "Comfy-Org/Wan_2.2_ComfyUI_Repackaged",
            "fb1388adc906ab39ffc26ee40e96b22886b56bc4",
            "split_files/vae/wan2.2_vae.safetensors",
            1409400960,
            "e40321bd36b9709991dae2530eb4ac303dd168276980d3e9bc4b6e2b75fed156",
        ),
    ],
)
def test_manifest_artifact_matches_the_approved_design_spec(
    artifact_id, destination, repo, revision, source, size, sha256
):
    manifest = _load_manifest()
    artifact = next(a for a in manifest["artifacts"] if a["id"] == artifact_id)
    assert artifact["destination"] == destination
    assert artifact["repo"] == repo
    assert artifact["revision"] == revision
    assert artifact["source"] == source
    assert artifact["bytes"] == size
    assert artifact["sha256"] == sha256
    assert "main" not in artifact["revision"]
    assert re.fullmatch(r"[0-9a-f]{40}", artifact["revision"])
    assert re.fullmatch(r"[0-9a-f]{64}", artifact["sha256"])


def test_fast_preset_selects_shared_encoder_plus_wan21():
    manifest = _load_manifest()
    ids = sorted(a["id"] for a in manifest["artifacts"] if "fast" in a["presets"])
    assert ids == ["fast-diffusion", "fast-vae", "shared-text-encoder"]


def test_quality_preset_selects_shared_encoder_plus_wan22():
    manifest = _load_manifest()
    ids = sorted(a["id"] for a in manifest["artifacts"] if "quality" in a["presets"])
    assert ids == ["quality-diffusion", "quality-vae", "shared-text-encoder"]


def test_all_preset_is_the_deduplicated_union():
    manifest = _load_manifest()
    fast = {a["id"] for a in manifest["artifacts"] if "fast" in a["presets"]}
    quality = {a["id"] for a in manifest["artifacts"] if "quality" in a["presets"]}
    all_ids = {a["id"] for a in manifest["artifacts"]}
    assert all_ids == fast | quality
    assert sum(a["bytes"] for a in manifest["artifacts"]) == 21_237_085_583


# ----------------------------------------------------------------------
# scripts/provision-video-models
# ----------------------------------------------------------------------


def test_provision_rejects_invalid_preset_argument():
    result = run(PROVISION_SCRIPT, ["bogus"])
    assert result.returncode == 2


def test_provision_downloads_verifies_and_atomically_places_file(tmp_path, fixture_server):
    source_root, base_url = fixture_server
    size, sha256 = _put_fixture_artifact(
        source_root, "acme/repo", "deadbeef", "path/model.bin", b"model-bytes-payload"
    )
    manifest_path = tmp_path / "manifest.json"
    _write_manifest(
        manifest_path,
        [
            {
                "id": "x",
                "destination": "sub/model.bin",
                "repo": "acme/repo",
                "revision": "deadbeef",
                "source": "path/model.bin",
                "bytes": size,
                "sha256": sha256,
                "presets": ["fast"],
            }
        ],
    )
    model_root = tmp_path / "models"

    result = run(
        PROVISION_SCRIPT,
        ["fast"],
        env_overrides={
            "VIDEO_MODEL_ROOT": str(model_root),
            "VIDEO_MODEL_MANIFEST": str(manifest_path),
            "VIDEO_MODEL_BASE_URL": base_url,
        },
    )

    assert result.returncode == 0, result.stderr
    final = model_root / "sub" / "model.bin"
    assert final.read_bytes() == b"model-bytes-payload"
    assert not (model_root / "sub" / "model.bin.part").exists()
    assert "model.bin" in result.stdout


def test_provision_skips_an_existing_valid_file_without_network(tmp_path):
    manifest_path = tmp_path / "manifest.json"
    content = b"already-here"
    sha256 = hashlib.sha256(content).hexdigest()
    _write_manifest(
        manifest_path,
        [
            {
                "id": "x",
                "destination": "sub/model.bin",
                "repo": "acme/repo",
                "revision": "deadbeef",
                "source": "path/model.bin",
                "bytes": len(content),
                "sha256": sha256,
                "presets": ["fast"],
            }
        ],
    )
    model_root = tmp_path / "models"
    (model_root / "sub").mkdir(parents=True)
    (model_root / "sub" / "model.bin").write_bytes(content)

    result = run(
        PROVISION_SCRIPT,
        ["fast"],
        env_overrides={
            "VIDEO_MODEL_ROOT": str(model_root),
            "VIDEO_MODEL_MANIFEST": str(manifest_path),
            # An unroutable base URL proves no network call is attempted.
            "VIDEO_MODEL_BASE_URL": "http://127.0.0.1:1",
        },
    )

    assert result.returncode == 0, result.stderr
    assert "already present" in result.stdout
    assert (model_root / "sub" / "model.bin").read_bytes() == content


def test_provision_resumes_a_partial_download_via_range_request(tmp_path, fixture_server):
    source_root, base_url = fixture_server
    content = b"0123456789ABCDEFGHIJ"
    size, sha256 = _put_fixture_artifact(
        source_root, "acme/repo", "deadbeef", "path/model.bin", content
    )
    manifest_path = tmp_path / "manifest.json"
    _write_manifest(
        manifest_path,
        [
            {
                "id": "x",
                "destination": "sub/model.bin",
                "repo": "acme/repo",
                "revision": "deadbeef",
                "source": "path/model.bin",
                "bytes": size,
                "sha256": sha256,
                "presets": ["fast"],
            }
        ],
    )
    model_root = tmp_path / "models" / "sub"
    model_root.mkdir(parents=True)
    (model_root / "model.bin.part").write_bytes(content[:10])

    result = run(
        PROVISION_SCRIPT,
        ["fast"],
        env_overrides={
            "VIDEO_MODEL_ROOT": str(tmp_path / "models"),
            "VIDEO_MODEL_MANIFEST": str(manifest_path),
            "VIDEO_MODEL_BASE_URL": base_url,
        },
    )

    assert result.returncode == 0, result.stderr
    assert (model_root / "model.bin").read_bytes() == content
    assert not (model_root / "model.bin.part").exists()


def test_provision_fails_closed_when_server_does_not_honor_resume(tmp_path):
    source_root = tmp_path / "fixture-src"
    source_root.mkdir()
    content = b"0123456789ABCDEFGHIJ"
    size, sha256 = _put_fixture_artifact(
        source_root, "acme/repo", "deadbeef", "path/model.bin", content
    )
    httpd = _serve(source_root, SimpleHTTPRequestHandler)
    try:
        port = httpd.server_address[1]
        manifest_path = tmp_path / "manifest.json"
        _write_manifest(
            manifest_path,
            [
                {
                    "id": "x",
                    "destination": "sub/model.bin",
                    "repo": "acme/repo",
                    "revision": "deadbeef",
                    "source": "path/model.bin",
                    "bytes": size,
                    "sha256": sha256,
                    "presets": ["fast"],
                }
            ],
        )
        model_root = tmp_path / "models" / "sub"
        model_root.mkdir(parents=True)
        (model_root / "model.bin.part").write_bytes(content[:10])

        result = run(
            PROVISION_SCRIPT,
            ["fast"],
            env_overrides={
                "VIDEO_MODEL_ROOT": str(tmp_path / "models"),
                "VIDEO_MODEL_MANIFEST": str(manifest_path),
                "VIDEO_MODEL_BASE_URL": f"http://127.0.0.1:{port}",
            },
        )
    finally:
        httpd.shutdown()
        httpd.server_close()

    assert result.returncode != 0
    assert "resume" in result.stderr.lower()


def test_provision_never_overwrites_or_deletes_an_invalid_existing_file(tmp_path):
    manifest_path = tmp_path / "manifest.json"
    _write_manifest(
        manifest_path,
        [
            {
                "id": "x",
                "destination": "sub/model.bin",
                "repo": "acme/repo",
                "revision": "deadbeef",
                "source": "path/model.bin",
                "bytes": 999,
                "sha256": "0" * 64,
                "presets": ["fast"],
            }
        ],
    )
    model_root = tmp_path / "models"
    (model_root / "sub").mkdir(parents=True)
    (model_root / "sub" / "model.bin").write_bytes(b"wrong-content")

    result = run(
        PROVISION_SCRIPT,
        ["fast"],
        env_overrides={
            "VIDEO_MODEL_ROOT": str(model_root),
            "VIDEO_MODEL_MANIFEST": str(manifest_path),
            "VIDEO_MODEL_BASE_URL": "http://127.0.0.1:1",
        },
    )

    assert result.returncode != 0
    assert (model_root / "sub" / "model.bin").read_bytes() == b"wrong-content"


def test_provision_rejects_path_traversal_in_manifest_destination(tmp_path):
    manifest_path = tmp_path / "manifest.json"
    _write_manifest(
        manifest_path,
        [
            {
                "id": "x",
                "destination": "../escape.bin",
                "repo": "acme/repo",
                "revision": "deadbeef",
                "source": "path/model.bin",
                "bytes": 5,
                "sha256": "0" * 64,
                "presets": ["fast"],
            }
        ],
    )
    model_root = tmp_path / "safe" / "models"
    model_root.mkdir(parents=True)

    result = run(
        PROVISION_SCRIPT,
        ["fast"],
        env_overrides={
            "VIDEO_MODEL_ROOT": str(model_root),
            "VIDEO_MODEL_MANIFEST": str(manifest_path),
            "VIDEO_MODEL_BASE_URL": "http://127.0.0.1:1",
        },
    )

    assert result.returncode != 0
    assert not (tmp_path / "safe" / "escape.bin").exists()


def test_provision_rejects_symlink_escape_from_model_root(tmp_path):
    outside = tmp_path / "outside"
    outside.mkdir()
    model_root = tmp_path / "models"
    model_root.mkdir()
    (model_root / "sub").symlink_to(outside, target_is_directory=True)

    manifest_path = tmp_path / "manifest.json"
    _write_manifest(
        manifest_path,
        [
            {
                "id": "x",
                "destination": "sub/model.bin",
                "repo": "acme/repo",
                "revision": "deadbeef",
                "source": "path/model.bin",
                "bytes": 5,
                "sha256": "0" * 64,
                "presets": ["fast"],
            }
        ],
    )

    result = run(
        PROVISION_SCRIPT,
        ["fast"],
        env_overrides={
            "VIDEO_MODEL_ROOT": str(model_root),
            "VIDEO_MODEL_MANIFEST": str(manifest_path),
            "VIDEO_MODEL_BASE_URL": "http://127.0.0.1:1",
        },
    )

    assert result.returncode != 0
    assert list(outside.iterdir()) == []


# ----------------------------------------------------------------------
# scripts/init-c2pa
# ----------------------------------------------------------------------


def test_init_c2pa_creates_p256_identity_with_correct_modes(tmp_path):
    root = tmp_path / "c2pa"

    result = run(INIT_C2PA_SCRIPT, [], env_overrides={"VIDEO_C2PA_ROOT": str(root)})

    assert result.returncode == 0, result.stderr
    key = root / "private-key.pem"
    cert = root / "certificate.pem"
    root_cert = root / "root-certificate.pem"
    assert sorted(p.name for p in root.iterdir()) == [
        "certificate.pem", "private-key.pem", "root-certificate.pem",
    ]
    assert stat.S_IMODE(root.stat().st_mode) == 0o700
    assert stat.S_IMODE(key.stat().st_mode) == 0o600

    key_check = subprocess.run(
        ["openssl", "pkey", "-in", str(key), "-noout", "-check"],
        capture_output=True, text=True,
    )
    assert key_check.returncode == 0

    cert_check = subprocess.run(
        ["openssl", "x509", "-in", str(cert), "-noout", "-text"],
        capture_output=True, text=True,
    )
    assert cert_check.returncode == 0
    assert "prime256v1" in cert_check.stdout or "P-256" in cert_check.stdout

    # The leaf must be issued by the root, not self-signed — c2patool's
    # trust model can't validate a leaf against itself as its own anchor.
    chain_check = subprocess.run(
        ["openssl", "verify", "-CAfile", str(root_cert), str(cert)],
        capture_output=True, text=True,
    )
    assert chain_check.returncode == 0, chain_check.stdout + chain_check.stderr

    key_material = key.read_text(encoding="utf-8")
    assert key_material not in result.stdout
    assert key_material not in result.stderr
    assert "PRIVATE KEY" not in result.stdout


def test_init_c2pa_is_idempotent_and_does_not_regenerate(tmp_path):
    root = tmp_path / "c2pa"
    first = run(INIT_C2PA_SCRIPT, [], env_overrides={"VIDEO_C2PA_ROOT": str(root)})
    assert first.returncode == 0, first.stderr
    key_bytes_before = (root / "private-key.pem").read_bytes()

    second = run(INIT_C2PA_SCRIPT, [], env_overrides={"VIDEO_C2PA_ROOT": str(root)})

    assert second.returncode == 0, second.stderr
    assert (root / "private-key.pem").read_bytes() == key_bytes_before
    assert "existing" in second.stdout.lower()


def test_init_c2pa_refuses_unexpected_existing_content(tmp_path):
    root = tmp_path / "c2pa"
    root.mkdir()
    (root / "notes.txt").write_text("unrelated file")

    result = run(INIT_C2PA_SCRIPT, [], env_overrides={"VIDEO_C2PA_ROOT": str(root)})

    assert result.returncode != 0
    assert not (root / "private-key.pem").exists()
    assert not (root / "certificate.pem").exists()
    assert (root / "notes.txt").read_text() == "unrelated file"


def test_init_c2pa_fails_closed_without_openssl(tmp_path):
    root = tmp_path / "c2pa"
    empty_bin = tmp_path / "empty-bin"
    empty_bin.mkdir()

    result = run(
        INIT_C2PA_SCRIPT,
        [],
        env_overrides={"VIDEO_C2PA_ROOT": str(root)},
        path_override=str(empty_bin),
    )

    assert result.returncode != 0
    assert "openssl" in result.stderr.lower()
    assert not root.exists() or list(root.iterdir()) == []
