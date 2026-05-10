"""Consent-token mint and verification for voice/face cloning.

A consent token is a small signed blob that:
  1. Names a `subject_id` (an opaque label for the person whose
     voice/face is being cloned).
  2. Pins a sha256 hash of the reference voice/face sample, so the
     consent applies only to that exact recording.
  3. Has an `expires_at` so consent isn't open-ended.
  4. Is signed with HMAC-SHA256 keyed on `AIOS_CONSENT_HMAC_KEY`.

Format:  base64url(json) + "." + base64url(hmac)

This module is local-first by design: there is no external CA, no
network call, no server-side database. The signing key lives in
`.env` (gitignored). If you rotate the key, every previously-issued
token becomes invalid — that's the point.

CLI:
    python -m safety.consent mint   --subject me --sample voice.wav --expires 2027-05-09
    python -m safety.consent verify --token <token> --sample voice.wav
"""
from __future__ import annotations

import argparse
import base64
import datetime as dt
import hashlib
import hmac
import json
import os
import sys
from pathlib import Path


# --------------------------------------------------------------------- helpers


def _b64url_encode(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode("ascii")


def _b64url_decode(s: str) -> bytes:
    pad = (-len(s)) % 4
    return base64.urlsafe_b64decode(s + "=" * pad)


def _sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(64 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


# --------------------------------------------------------------------- mint


def mint(
    subject_id: str,
    voice_sample_path: str | Path,
    *,
    expires_at: dt.datetime,
    hmac_key: bytes,
    scope: str = "personal-use",
) -> str:
    if not subject_id or not subject_id.strip():
        raise ValueError("subject_id is required")
    if not hmac_key:
        raise ValueError("hmac_key is required (set AIOS_CONSENT_HMAC_KEY)")

    payload = {
        "subject_id": subject_id,
        "voice_sample_sha256": _sha256_file(voice_sample_path),
        "scope": scope,
        "issued_at": dt.datetime.now(dt.timezone.utc).isoformat(),
        "expires_at": expires_at.astimezone(dt.timezone.utc).isoformat(),
    }
    body = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    sig = hmac.new(hmac_key, body, hashlib.sha256).digest()
    return _b64url_encode(body) + "." + _b64url_encode(sig)


# --------------------------------------------------------------------- verify


class ConsentError(ValueError):
    """Raised when a consent token fails verification."""


def verify(
    token: str,
    voice_sample_bytes: bytes,
    *,
    hmac_key: bytes,
    now: dt.datetime | None = None,
) -> dict:
    """Verify a token and return the payload, or raise ConsentError."""
    if not hmac_key:
        raise ConsentError("hmac_key is required")
    try:
        body_b64, sig_b64 = token.split(".")
        body = _b64url_decode(body_b64)
        sig = _b64url_decode(sig_b64)
    except Exception as e:
        raise ConsentError(f"malformed token: {e}")

    expected = hmac.new(hmac_key, body, hashlib.sha256).digest()
    if not hmac.compare_digest(sig, expected):
        raise ConsentError("signature mismatch")

    try:
        payload = json.loads(body)
    except Exception as e:
        raise ConsentError(f"malformed payload: {e}")

    # Expiry
    now = now or dt.datetime.now(dt.timezone.utc)
    try:
        expires = dt.datetime.fromisoformat(payload["expires_at"])
    except Exception as e:
        raise ConsentError(f"bad expires_at: {e}")
    if now > expires:
        raise ConsentError(f"consent expired at {expires.isoformat()}")

    # Sample binding — consent is bound to a specific recording, not transferable.
    sample_hash = hashlib.sha256(voice_sample_bytes).hexdigest()
    expected_hash = payload.get("voice_sample_sha256", "")
    if not hmac.compare_digest(sample_hash, expected_hash):
        raise ConsentError("voice sample hash does not match consent")

    return payload


# --------------------------------------------------------------------- CLI


def _cli(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Mint or verify ai-os consent tokens.")
    sub = p.add_subparsers(dest="cmd", required=True)

    m = sub.add_parser("mint", help="Mint a new consent token")
    m.add_argument("--subject", required=True, help="opaque subject id (e.g. alice-2026-05)")
    m.add_argument("--sample", required=True, help="path to reference voice sample (.wav)")
    m.add_argument("--expires", required=True, help="ISO date, e.g. 2027-05-09")
    m.add_argument("--scope", default="personal-use")
    m.add_argument("--out", help="write token here (default: stdout)")

    v = sub.add_parser("verify", help="Verify a consent token against a sample")
    v.add_argument("--token", required=True, help="consent token string")
    v.add_argument("--sample", required=True, help="path to voice sample")

    args = p.parse_args(argv)

    hmac_key = os.environ.get("AIOS_CONSENT_HMAC_KEY", "").encode()
    if not hmac_key:
        sys.stderr.write("ERROR: AIOS_CONSENT_HMAC_KEY not set in env\n")
        return 1

    if args.cmd == "mint":
        # Accept date-only or full ISO. Default to end-of-day UTC for date-only.
        s = args.expires
        if "T" not in s:
            s = s + "T23:59:59+00:00"
        expires = dt.datetime.fromisoformat(s)
        if expires.tzinfo is None:
            expires = expires.replace(tzinfo=dt.timezone.utc)
        token = mint(args.subject, args.sample,
                     expires_at=expires, hmac_key=hmac_key, scope=args.scope)
        if args.out:
            Path(args.out).write_text(token + "\n")
            sys.stderr.write(f"OK: wrote consent token for subject={args.subject!r} "
                             f"to {args.out} (expires {expires.isoformat()})\n")
        else:
            print(token)
            sys.stderr.write(f"OK: minted consent for subject={args.subject!r}, "
                             f"expires {expires.isoformat()}\n")
        return 0

    if args.cmd == "verify":
        sample_bytes = Path(args.sample).read_bytes()
        try:
            payload = verify(args.token, sample_bytes, hmac_key=hmac_key)
        except ConsentError as e:
            sys.stderr.write(f"REJECTED: {e}\n")
            return 2
        print(json.dumps(payload, indent=2, sort_keys=True))
        return 0

    return 1


if __name__ == "__main__":
    sys.exit(_cli())
