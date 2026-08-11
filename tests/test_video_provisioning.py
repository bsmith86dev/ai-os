"""Explicit, non-destructive verification for video model/signing provisioning.

These tests run the real scripts as subprocesses against temporary roots and
a local fixture HTTP server. They never contact Hugging Face, never touch
`data/`, `models/`, or `secrets/`, and never require a GPU.
"""

import hashlib
import json
import os
import re
import signal
import shutil
import socketserver
import ssl
import stat
import subprocess
import sys
import threading
import time
from http.server import SimpleHTTPRequestHandler
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
PROVISION_SCRIPT = REPO_ROOT / "scripts" / "provision-video-models"
INIT_C2PA_SCRIPT = REPO_ROOT / "scripts" / "init-c2pa"
VIDEO_STATUS_SCRIPT = REPO_ROOT / "scripts" / "video-status"
MANIFEST_PATH = REPO_ROOT / "services" / "comfyui" / "video-models.json"

BASH = shutil.which("bash")


def run(script, args, *, env_overrides=None, path_override=None, timeout=30):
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
        timeout=timeout,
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


def _status_artifact(artifact_id, destination, content, presets):
    return {
        "id": artifact_id,
        "destination": destination,
        "bytes": len(content),
        "sha256": hashlib.sha256(content).hexdigest(),
        "presets": presets,
    }


def _prepare_video_status_fixture(tmp_path):
    model_root = tmp_path / "models"
    model_root.mkdir()
    content_by_id = {
        "shared-text-encoder": b"fixture shared encoder",
        "fast-diffusion": b"fixture fast diffusion",
        "fast-vae": b"fixture fast vae",
        "quality-diffusion": b"fixture quality diffusion",
    }
    artifacts = [
        _status_artifact(
            "shared-text-encoder",
            "text_encoders/shared.bin",
            content_by_id["shared-text-encoder"],
            ["fast", "quality"],
        ),
        _status_artifact(
            "fast-diffusion",
            "diffusion_models/fast.bin",
            content_by_id["fast-diffusion"],
            ["fast"],
        ),
        _status_artifact(
            "fast-vae",
            "vae/fast.bin",
            content_by_id["fast-vae"],
            ["fast"],
        ),
        _status_artifact(
            "quality-diffusion",
            "diffusion_models/quality.bin",
            content_by_id["quality-diffusion"],
            ["quality"],
        ),
    ]
    for artifact in artifacts:
        if "fast" not in artifact["presets"]:
            continue
        target = model_root / artifact["destination"]
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(content_by_id[artifact["id"]])

    manifest_path = tmp_path / "video-models.json"
    _write_manifest(manifest_path, artifacts)
    c2pa_root = tmp_path / "c2pa"
    init = run(
        INIT_C2PA_SCRIPT,
        [],
        env_overrides={"VIDEO_C2PA_ROOT": str(c2pa_root)},
    )
    assert init.returncode == 0, init.stderr

    return {
        "artifacts": artifacts,
        "content_by_id": content_by_id,
        "manifest_path": manifest_path,
        "model_root": model_root,
        "c2pa_root": c2pa_root,
        "env": {
            "VIDEO_MODEL_ROOT": str(model_root),
            "VIDEO_MODEL_MANIFEST": str(manifest_path),
            "VIDEO_C2PA_ROOT": str(c2pa_root),
        },
    }


def _run_video_status(
    fixture, *, args=None, path_override=None, extra_env=None, timeout=30
):
    env = dict(fixture["env"])
    if extra_env:
        env.update(extra_env)
    return run(
        VIDEO_STATUS_SCRIPT,
        args or [],
        env_overrides=env,
        path_override=path_override,
        timeout=timeout,
    )


def _prerequisite_paths(fixture):
    paths = [fixture["manifest_path"]]
    for root in (fixture["model_root"], fixture["c2pa_root"]):
        paths.append(root)
        paths.extend(sorted(root.rglob("*")))
    return paths


def _set_stale_atimes(paths):
    stale_atime_ns = 946_684_800_000_000_000
    for path in reversed(paths):
        metadata = path.lstat()
        os.utime(
            path,
            ns=(stale_atime_ns, metadata.st_mtime_ns),
            follow_symlinks=False,
        )


def _snapshot_metadata(paths):
    snapshot = {}
    for path in paths:
        metadata = path.lstat()
        snapshot[str(path)] = (
            stat.S_IMODE(metadata.st_mode),
            metadata.st_size,
            metadata.st_atime_ns,
            metadata.st_mtime_ns,
        )
    return snapshot


def _generate_test_identity(root, curve):
    """Generate an otherwise-valid local chain for negative crypto fixtures."""
    work = root.parent / f"{root.name}-fixture"
    root.mkdir(mode=0o700)
    work.mkdir(mode=0o700)
    root_key = work / "root-key.pem"
    root_cert = root / "root-certificate.pem"
    key = root / "private-key.pem"
    csr = work / "leaf.csr"
    cert = root / "certificate.pem"
    ext = work / "leaf.ext"
    ext.write_text(
        "keyUsage=critical,digitalSignature\n"
        "extendedKeyUsage=emailProtection\n"
        "basicConstraints=critical,CA:false\n",
        encoding="utf-8",
    )
    commands = [
        ["openssl", "ecparam", "-name", curve, "-genkey", "-noout", "-out", root_key],
        [
            "openssl", "req", "-new", "-x509", "-sha256", "-days", "30",
            "-key", root_key, "-out", root_cert,
            "-subj", "/O=ai-os test/CN=test root",
            "-addext", "keyUsage=critical,keyCertSign,cRLSign",
            "-addext", "basicConstraints=critical,CA:true,pathlen:0",
        ],
        ["openssl", "ecparam", "-name", curve, "-genkey", "-noout", "-out", key],
        [
            "openssl", "req", "-new", "-key", key, "-out", csr,
            "-subj", "/O=ai-os test/CN=test signer",
        ],
        [
            "openssl", "x509", "-req", "-in", csr, "-CA", root_cert,
            "-CAkey", root_key, "-CAcreateserial", "-days", "30", "-sha256",
            "-out", cert, "-extfile", ext,
        ],
    ]
    for command in commands:
        subprocess.run(
            [str(part) for part in command],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
    root.chmod(0o700)
    key.chmod(0o600)
    cert.chmod(0o644)
    root_cert.chmod(0o644)
    return root


def _limited_openssl_path(tmp_path, script):
    limited_bin = tmp_path / "limited-openssl-bin"
    limited_bin.mkdir()
    (limited_bin / "python3").symlink_to(sys.executable)
    openssl = limited_bin / "openssl"
    openssl.write_text(script, encoding="utf-8")
    openssl.chmod(0o755)
    return str(limited_bin)


def _expire_identity_certificate(root, entry):
    work = root.parent / f"{root.name}-fixture"
    certificate_path = root / entry
    root_key = work / "root-key.pem"
    root_cert = root / "root-certificate.pem"
    database = work / "expired-index.txt"
    serial = work / "expired-serial"
    new_certs = work / "expired-certs"
    config = work / "expired-ca.cnf"
    expired = work / f"expired-{entry}"
    new_certs.mkdir()
    database.write_text("", encoding="utf-8")
    serial.write_text("1000\n", encoding="utf-8")
    config.write_text(
        f"""[ ca ]
default_ca = local_ca

[ local_ca ]
database = {database}
serial = {serial}
new_certs_dir = {new_certs}
certificate = {root_cert}
private_key = {root_key}
default_md = sha256
default_days = 30
policy = local_policy
unique_subject = no
copy_extensions = none

[ local_policy ]
organizationName = optional
commonName = supplied

[ leaf_ext ]
keyUsage = critical,digitalSignature
extendedKeyUsage = emailProtection
basicConstraints = critical,CA:false

[ root_ext ]
keyUsage = critical,keyCertSign,cRLSign
basicConstraints = critical,CA:true,pathlen:0
subjectKeyIdentifier = hash
authorityKeyIdentifier = keyid:always
""",
        encoding="utf-8",
    )
    if entry == "certificate.pem":
        request = work / "leaf.csr"
        self_sign_args = []
        extension = "leaf_ext"
    else:
        request = work / "expired-root.csr"
        subprocess.run(
            [
                "openssl",
                "req",
                "-new",
                "-key",
                str(root_key),
                "-out",
                str(request),
                "-subj",
                "/O=ai-os test/CN=test root",
            ],
            check=True,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        self_sign_args = ["-selfsign", "-keyfile", str(root_key)]
        extension = "root_ext"
    subprocess.run(
        [
            "openssl",
            "ca",
            "-config",
            str(config),
            "-batch",
            *self_sign_args,
            "-in",
            str(request),
            "-out",
            str(expired),
            "-startdate",
            "20000101000000Z",
            "-enddate",
            "20010101000000Z",
            "-extensions",
            extension,
            "-notext",
        ],
        check=True,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    shutil.copyfile(expired, certificate_path)


def _replace_with_expired_identity(fixture, entry):
    shutil.rmtree(fixture["c2pa_root"])
    _generate_test_identity(fixture["c2pa_root"], "prime256v1")
    _expire_identity_certificate(fixture["c2pa_root"], entry)


def _kill_recorded_process(pid_path):
    if not pid_path.exists():
        return
    try:
        os.kill(int(pid_path.read_text(encoding="utf-8")), signal.SIGKILL)
    except (ProcessLookupError, ValueError):
        pass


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


# ----------------------------------------------------------------------
# scripts/video-status
# ----------------------------------------------------------------------


def test_video_status_accepts_valid_fast_models_and_signing_identity(tmp_path):
    fixture = _prepare_video_status_fixture(tmp_path)

    result = _run_video_status(fixture)

    assert result.returncode == 0, result.stdout + result.stderr
    assert "OK model:shared-text-encoder text_encoders/shared.bin" in result.stdout
    assert "OK signing:identity" in result.stdout
    assert result.stdout.splitlines()[-1] == "READY video prerequisites: fast"
    assert result.stderr == ""


def test_video_status_preserves_stale_prerequisite_metadata(tmp_path):
    fixture = _prepare_video_status_fixture(tmp_path)
    paths = _prerequisite_paths(fixture)
    _set_stale_atimes(paths)
    before = _snapshot_metadata(paths)

    result = _run_video_status(fixture)

    assert result.returncode == 0, result.stdout + result.stderr
    assert _snapshot_metadata(paths) == before


def test_video_status_does_not_require_quality_only_artifacts(tmp_path):
    fixture = _prepare_video_status_fixture(tmp_path)
    quality = fixture["model_root"] / "diffusion_models" / "quality.bin"
    assert not quality.exists()

    result = _run_video_status(fixture)

    assert result.returncode == 0, result.stdout + result.stderr
    assert "quality-diffusion" not in result.stdout
    assert result.stdout.splitlines()[-1] == "READY video prerequisites: fast"


@pytest.mark.parametrize(
    ("mutation", "reason"),
    [
        ("non-object", "schema"),
        ("invalid-presets", "schema"),
        ("missing-required-field", "schema"),
        ("duplicate-id", "duplicate-id"),
        ("duplicate-destination", "duplicate-destination"),
    ],
)
def test_video_status_validates_every_manifest_entry_fail_closed(
    tmp_path, mutation, reason
):
    fixture = _prepare_video_status_fixture(tmp_path)
    quality_index = next(
        index
        for index, artifact in enumerate(fixture["artifacts"])
        if artifact["id"] == "quality-diffusion"
    )
    quality = fixture["artifacts"][quality_index]
    if mutation == "non-object":
        fixture["artifacts"][quality_index] = "not-an-object"
    elif mutation == "invalid-presets":
        quality["presets"] = "quality"
    elif mutation == "missing-required-field":
        quality.pop("sha256")
    elif mutation == "duplicate-id":
        quality["id"] = "fast-diffusion"
    else:
        quality["destination"] = "diffusion_models/fast.bin"
    _write_manifest(fixture["manifest_path"], fixture["artifacts"])

    result = _run_video_status(fixture)

    assert result.returncode == 1
    assert f"INVALID manifest:entry-{quality_index} ({reason})" in result.stdout
    assert result.stdout.splitlines()[-1] == "NOT READY video prerequisites: fast"


def test_video_status_rejects_terminal_controls_in_manifest_labels(tmp_path):
    fixture = _prepare_video_status_fixture(tmp_path)
    artifact = next(a for a in fixture["artifacts"] if a["id"] == "fast-diffusion")
    artifact["destination"] = "diffusion_models/\tfast\x1b[31m.bin"
    _write_manifest(fixture["manifest_path"], fixture["artifacts"])

    result = _run_video_status(fixture)

    assert result.returncode == 1
    assert "INVALID model:fast-diffusion (unsafe-destination)" in result.stdout
    assert "\t" not in result.stdout
    assert "\x1b" not in result.stdout


def test_video_status_reports_missing_roots_without_creating_them(tmp_path):
    manifest_path = tmp_path / "video-models.json"
    _write_manifest(
        manifest_path,
        [_status_artifact("fast-model", "models/fast.bin", b"expected", ["fast"])],
    )
    model_root = tmp_path / "absent-models"
    c2pa_root = tmp_path / "absent-c2pa"
    fixture = {
        "env": {
            "VIDEO_MODEL_ROOT": str(model_root),
            "VIDEO_MODEL_MANIFEST": str(manifest_path),
            "VIDEO_C2PA_ROOT": str(c2pa_root),
        }
    }

    result = _run_video_status(fixture)

    assert result.returncode == 1
    assert "MISSING model:fast-model models/fast.bin" in result.stdout
    assert "MISSING signing:root" in result.stdout
    assert result.stdout.splitlines()[-1] == "NOT READY video prerequisites: fast"
    assert not model_root.exists()
    assert not c2pa_root.exists()


@pytest.mark.parametrize(
    ("mutation", "reason"),
    [
        ("size", "size"),
        ("checksum", "checksum"),
        ("symlink", "symlink"),
        ("nonregular", "type"),
        ("traversal", "unsafe-destination"),
    ],
)
def test_video_status_rejects_invalid_fast_model_entries(tmp_path, mutation, reason):
    fixture = _prepare_video_status_fixture(tmp_path)
    artifact = next(a for a in fixture["artifacts"] if a["id"] == "fast-diffusion")
    target = fixture["model_root"] / artifact["destination"]
    if mutation == "size":
        target.write_bytes(b"wrong-size")
    elif mutation == "checksum":
        target.write_bytes(b"x" * artifact["bytes"])
    elif mutation == "symlink":
        outside = tmp_path / "outside-fast.bin"
        outside.write_bytes(fixture["content_by_id"]["fast-diffusion"])
        target.unlink()
        target.symlink_to(outside)
    elif mutation == "nonregular":
        target.unlink()
        target.mkdir()
    else:
        artifact["destination"] = "../outside-fast.bin"
        (tmp_path / "outside-fast.bin").write_bytes(
            fixture["content_by_id"]["fast-diffusion"]
        )
        _write_manifest(fixture["manifest_path"], fixture["artifacts"])

    result = _run_video_status(fixture)

    assert result.returncode == 1
    assert f"INVALID model:fast-diffusion" in result.stdout
    assert f"({reason})" in result.stdout
    assert result.stdout.splitlines()[-1] == "NOT READY video prerequisites: fast"


def test_video_status_rejects_symlinked_model_directory_component(tmp_path):
    fixture = _prepare_video_status_fixture(tmp_path)
    component = fixture["model_root"] / "diffusion_models"
    moved = tmp_path / "moved-diffusion-models"
    component.rename(moved)
    component.symlink_to(moved, target_is_directory=True)

    result = _run_video_status(fixture)

    assert result.returncode == 1
    assert "INVALID model:fast-diffusion diffusion_models/fast.bin (symlink)" in result.stdout


@pytest.mark.parametrize(
    "entry",
    ["private-key.pem", "certificate.pem", "root-certificate.pem"],
)
def test_video_status_reports_each_missing_signing_entry(tmp_path, entry):
    fixture = _prepare_video_status_fixture(tmp_path)
    (fixture["c2pa_root"] / entry).unlink()

    result = _run_video_status(fixture)

    assert result.returncode == 1
    assert f"MISSING signing:{entry}" in result.stdout
    assert result.stdout.splitlines()[-1] == "NOT READY video prerequisites: fast"


@pytest.mark.parametrize(
    "entry",
    ["private-key.pem", "certificate.pem", "root-certificate.pem"],
)
def test_video_status_rejects_symlinked_signing_entries(tmp_path, entry):
    fixture = _prepare_video_status_fixture(tmp_path)
    target = fixture["c2pa_root"] / entry
    outside = tmp_path / f"outside-{entry}"
    outside.write_bytes(target.read_bytes())
    target.unlink()
    target.symlink_to(outside)

    result = _run_video_status(fixture)

    assert result.returncode == 1
    assert f"INVALID signing:{entry} (symlink)" in result.stdout


def test_video_status_rejects_symlinked_signing_root(tmp_path):
    fixture = _prepare_video_status_fixture(tmp_path)
    real_root = fixture["c2pa_root"]
    linked_root = tmp_path / "linked-c2pa"
    linked_root.symlink_to(real_root, target_is_directory=True)
    fixture["env"]["VIDEO_C2PA_ROOT"] = str(linked_root)

    result = _run_video_status(fixture)

    assert result.returncode == 1
    assert "INVALID signing:root (symlink)" in result.stdout


def test_video_status_rejects_non_directory_signing_root(tmp_path):
    fixture = _prepare_video_status_fixture(tmp_path)
    root_file = tmp_path / "c2pa-file"
    root_file.write_text("not a directory", encoding="utf-8")
    fixture["env"]["VIDEO_C2PA_ROOT"] = str(root_file)

    result = _run_video_status(fixture)

    assert result.returncode == 1
    assert "INVALID signing:root (type)" in result.stdout


def test_video_status_rejects_insecure_root_and_private_key_permissions(tmp_path):
    fixture = _prepare_video_status_fixture(tmp_path)
    fixture["c2pa_root"].chmod(0o755)
    (fixture["c2pa_root"] / "private-key.pem").chmod(0o644)

    result = _run_video_status(fixture)

    assert result.returncode == 1
    assert "INVALID signing:root (permissions)" in result.stdout
    assert "INVALID signing:private-key.pem (permissions)" in result.stdout


def test_video_status_rejects_non_regular_signing_entry(tmp_path):
    fixture = _prepare_video_status_fixture(tmp_path)
    cert = fixture["c2pa_root"] / "certificate.pem"
    cert.unlink()
    cert.mkdir()

    result = _run_video_status(fixture)

    assert result.returncode == 1
    assert "INVALID signing:certificate.pem (type)" in result.stdout


@pytest.mark.parametrize(
    "entry",
    ["private-key.pem", "certificate.pem", "root-certificate.pem"],
)
def test_video_status_rejects_malformed_signing_material_without_leaking_it(
    tmp_path, entry
):
    fixture = _prepare_video_status_fixture(tmp_path)
    secret_sentinel = "DO-NOT-PRINT-PRIVATE-MATERIAL"
    (fixture["c2pa_root"] / entry).write_text(secret_sentinel, encoding="utf-8")

    result = _run_video_status(fixture)

    assert result.returncode == 1
    assert "INVALID signing:identity" in result.stdout
    combined = result.stdout + result.stderr
    assert secret_sentinel not in combined
    assert "Could not read" not in combined
    assert "error:" not in combined.lower()


def test_video_status_rejects_encrypted_private_key_noninteractively(tmp_path):
    fixture = _prepare_video_status_fixture(tmp_path)
    key = fixture["c2pa_root"] / "private-key.pem"
    encrypted = tmp_path / "encrypted-private-key.pem"
    subprocess.run(
        [
            "openssl",
            "pkey",
            "-in",
            str(key),
            "-aes-256-cbc",
            "-passout",
            "pass:test-only-password",
            "-out",
            str(encrypted),
        ],
        check=True,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    shutil.copyfile(encrypted, key)

    started = time.monotonic()
    result = _run_video_status(fixture)

    assert time.monotonic() - started < 5
    assert result.returncode == 1
    assert "INVALID signing:identity (malformed)" in result.stdout
    assert "test-only-password" not in result.stdout + result.stderr


def test_video_status_times_out_hanging_openssl_deterministically(tmp_path):
    fixture = _prepare_video_status_fixture(tmp_path)
    limited_path = _limited_openssl_path(
        tmp_path,
        "#!/bin/sh\n/bin/sleep 10\n",
    )

    started = time.monotonic()
    result = _run_video_status(fixture, path_override=limited_path, timeout=5)

    assert time.monotonic() - started < 5
    assert result.returncode == 1
    assert "INVALID signing:identity (timeout)" in result.stdout
    assert result.stdout.splitlines()[-1] == "NOT READY video prerequisites: fast"
    assert result.stderr == ""


def test_video_status_timeout_ignores_detached_descendant_holding_stdout(tmp_path):
    fixture = _prepare_video_status_fixture(tmp_path)
    direct_pid = tmp_path / "openssl-direct.pid"
    detached_pid = tmp_path / "openssl-detached.pid"
    limited_path = _limited_openssl_path(
        tmp_path,
        """#!/bin/sh
printf '%s\n' "$$" > "$OPENSSL_DIRECT_PID"
/usr/bin/setsid /bin/sh -c 'printf "%s\\n" "$$" > "$OPENSSL_DETACHED_PID"; exec /bin/sleep 5' &
/bin/sleep 5
""",
    )

    try:
        started = time.monotonic()
        result = _run_video_status(
            fixture,
            path_override=limited_path,
            extra_env={
                "OPENSSL_DIRECT_PID": str(direct_pid),
                "OPENSSL_DETACHED_PID": str(detached_pid),
            },
            timeout=4,
        )

        assert time.monotonic() - started < 4
        assert result.returncode == 1
        assert "INVALID signing:identity (timeout)" in result.stdout
        assert not Path(f"/proc/{direct_pid.read_text(encoding='utf-8').strip()}").exists()
    finally:
        _kill_recorded_process(direct_pid)
        _kill_recorded_process(detached_pid)


def test_video_status_rejects_key_certificate_mismatch(tmp_path):
    fixture = _prepare_video_status_fixture(tmp_path)
    second_root = tmp_path / "second-c2pa"
    second = run(
        INIT_C2PA_SCRIPT,
        [],
        env_overrides={"VIDEO_C2PA_ROOT": str(second_root)},
    )
    assert second.returncode == 0, second.stderr
    shutil.copyfile(second_root / "private-key.pem", fixture["c2pa_root"] / "private-key.pem")

    result = _run_video_status(fixture)

    assert result.returncode == 1
    assert "INVALID signing:identity (key-certificate-mismatch)" in result.stdout


def test_video_status_rejects_identical_leaf_and_root_certificates(tmp_path):
    fixture = _prepare_video_status_fixture(tmp_path)
    shutil.copyfile(
        fixture["c2pa_root"] / "certificate.pem",
        fixture["c2pa_root"] / "root-certificate.pem",
    )

    result = _run_video_status(fixture)

    assert result.returncode == 1
    assert "INVALID signing:identity (identical-leaf-root)" in result.stdout


def test_video_status_rejects_non_p256_signing_material(tmp_path):
    fixture = _prepare_video_status_fixture(tmp_path)
    shutil.rmtree(fixture["c2pa_root"])
    _generate_test_identity(fixture["c2pa_root"], "secp384r1")

    result = _run_video_status(fixture)

    assert result.returncode == 1
    assert "INVALID signing:identity (curve)" in result.stdout


def test_video_status_rejects_leaf_not_verifiable_by_root(tmp_path):
    fixture = _prepare_video_status_fixture(tmp_path)
    second_root = tmp_path / "second-c2pa"
    second = run(
        INIT_C2PA_SCRIPT,
        [],
        env_overrides={"VIDEO_C2PA_ROOT": str(second_root)},
    )
    assert second.returncode == 0, second.stderr
    shutil.copyfile(
        second_root / "root-certificate.pem",
        fixture["c2pa_root"] / "root-certificate.pem",
    )

    result = _run_video_status(fixture)

    assert result.returncode == 1
    assert "INVALID signing:identity (unverifiable)" in result.stdout


def test_video_status_rejects_corrupted_root_self_signature(tmp_path):
    fixture = _prepare_video_status_fixture(tmp_path)
    root_cert = fixture["c2pa_root"] / "root-certificate.pem"
    der = bytearray(ssl.PEM_cert_to_DER_cert(root_cert.read_text(encoding="utf-8")))
    der[-1] ^= 0x01
    root_cert.write_text(ssl.DER_cert_to_PEM_cert(bytes(der)), encoding="utf-8")

    result = _run_video_status(fixture)

    assert result.returncode == 1
    assert "INVALID signing:identity (root-self-signature)" in result.stdout


def test_video_status_rejects_expired_leaf_certificate(tmp_path):
    fixture = _prepare_video_status_fixture(tmp_path)
    _replace_with_expired_identity(fixture, "certificate.pem")

    result = _run_video_status(fixture)

    assert result.returncode == 1
    assert "INVALID signing:identity (expired)" in result.stdout


def test_video_status_rejects_expired_root_certificate(tmp_path):
    fixture = _prepare_video_status_fixture(tmp_path)
    _replace_with_expired_identity(fixture, "root-certificate.pem")

    result = _run_video_status(fixture)

    assert result.returncode == 1
    assert "INVALID signing:identity (expired)" in result.stdout


def test_video_status_uses_bound_c2pa_snapshots_after_path_swap(tmp_path):
    fixture = _prepare_video_status_fixture(tmp_path)
    real_openssl = shutil.which("openssl")
    log = tmp_path / "openssl-arguments.log"
    marker = tmp_path / "openssl-swap.marker"
    moved_root = tmp_path / "c2pa-before-swap"
    wrapper = f"""#!/bin/sh
printf '%s\\n' "$*" >> "$OPENSSL_TEST_LOG"
if [ ! -e "$OPENSSL_SWAP_MARKER" ]; then
  : > "$OPENSSL_SWAP_MARKER"
  /bin/mv "$OPENSSL_SWAP_ROOT" "$OPENSSL_SWAP_MOVED_ROOT"
  /bin/mkdir "$OPENSSL_SWAP_ROOT"
  /bin/chmod 700 "$OPENSSL_SWAP_ROOT"
  printf '%s\\n' BROKEN > "$OPENSSL_SWAP_ROOT/private-key.pem"
  printf '%s\\n' BROKEN > "$OPENSSL_SWAP_ROOT/certificate.pem"
  printf '%s\\n' BROKEN > "$OPENSSL_SWAP_ROOT/root-certificate.pem"
  /bin/chmod 600 "$OPENSSL_SWAP_ROOT/private-key.pem"
fi
exec "{real_openssl}" "$@"
"""
    limited_path = _limited_openssl_path(tmp_path, wrapper)

    result = _run_video_status(
        fixture,
        path_override=limited_path,
        extra_env={
            "OPENSSL_TEST_LOG": str(log),
            "OPENSSL_SWAP_MARKER": str(marker),
            "OPENSSL_SWAP_ROOT": str(fixture["c2pa_root"]),
            "OPENSSL_SWAP_MOVED_ROOT": str(moved_root),
        },
    )

    arguments = log.read_text(encoding="utf-8")
    assert result.returncode == 0, result.stdout + result.stderr
    assert "/proc/self/fd/" in arguments
    assert str(fixture["c2pa_root"]) not in arguments
    assert result.stdout.splitlines()[-1] == "READY video prerequisites: fast"


def test_video_status_reports_missing_openssl_without_raw_diagnostics(tmp_path):
    fixture = _prepare_video_status_fixture(tmp_path)
    limited_bin = tmp_path / "limited-bin"
    limited_bin.mkdir()
    (limited_bin / "python3").symlink_to(sys.executable)

    result = _run_video_status(fixture, path_override=str(limited_bin))

    assert result.returncode == 1
    assert "INVALID signing:openssl (unavailable)" in result.stdout
    assert result.stdout.splitlines()[-1] == "NOT READY video prerequisites: fast"
    assert result.stderr == ""


def test_video_status_rejects_unexpected_arguments_without_mutation(tmp_path):
    fixture = _prepare_video_status_fixture(tmp_path)
    before = sorted(str(path.relative_to(tmp_path)) for path in tmp_path.rglob("*"))

    result = _run_video_status(fixture, args=["fast"])

    after = sorted(str(path.relative_to(tmp_path)) for path in tmp_path.rglob("*"))
    assert result.returncode == 2
    assert "Usage: video-status" in result.stderr
    assert before == after
