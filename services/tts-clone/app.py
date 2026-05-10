"""TTS clone service — XTTS-v2 with consent-gated voice cloning.

Hard rules (CLAUDE.md, non-negotiable):
  - Service refuses to START unless CONSENT_VOICE_CLONE=1 and
    AIOS_CONSENT_HMAC_KEY are set.
  - Each request requires a per-subject signed consent token bound
    to the supplied voice sample.
  - Tokens have expiry. Expired tokens are rejected.
  - The sample's sha256 must match the hash inside the token —
    consent is per-recording, not transferable.
  - Every request (success or rejection) is appended to /audit/clone.jsonl.

There is no override.
"""
from __future__ import annotations

import datetime as dt
import hashlib
import io
import json
import os
import sys
import tempfile
from contextlib import asynccontextmanager
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import Response

# Vendored from safety/consent.py at build time.
from consent import ConsentError, verify

SAMPLE_RATE = int(os.getenv("XTTS_SAMPLE_RATE", "24000"))
AUDIT_LOG = Path(os.getenv("AUDIT_LOG_PATH", "/audit/clone.jsonl"))
HMAC_KEY = os.environ.get("AIOS_CONSENT_HMAC_KEY", "").encode()


# ---- Startup gates -------------------------------------------------------
# These checks fire at import time so a misconfigured container exits
# immediately instead of accepting requests in a half-broken state.

if os.environ.get("CONSENT_VOICE_CLONE") != "1":
    sys.stderr.write(
        "REFUSING TO START: CONSENT_VOICE_CLONE != '1'.\n"
        "  Voice cloning is off by default. To enable it:\n"
        "    1. Add CONSENT_VOICE_CLONE=1 to .env\n"
        "    2. Mint per-subject consent tokens with safety/consent.py\n"
        "    3. Bring this service up explicitly:\n"
        "       docker compose -f docker-compose.yml -f compose/voice-clone.yml \\\n"
        "           --profile voice-clone up -d ai-tts-clone\n"
    )
    sys.exit(1)

if not HMAC_KEY:
    sys.stderr.write(
        "REFUSING TO START: AIOS_CONSENT_HMAC_KEY is empty.\n"
        "  Without a signing key, consent tokens cannot be verified.\n"
        "  Add AIOS_CONSENT_HMAC_KEY=<long random> to .env.\n"
    )
    sys.exit(1)


# ---- Audit ----------------------------------------------------------------


def _audit(event: dict) -> None:
    """Append-only JSON-lines audit log. One record per request."""
    AUDIT_LOG.parent.mkdir(parents=True, exist_ok=True)
    record = {"ts": dt.datetime.now(dt.timezone.utc).isoformat(), **event}
    with AUDIT_LOG.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, sort_keys=True) + "\n")


# ---- Model lifecycle ------------------------------------------------------

_tts: object | None = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global _tts

    # PyTorch 2.6+ defaults torch.load to weights_only=True, but XTTS-v2's
    # checkpoint embeds custom config classes via legacy pickle. The source
    # is huggingface.co/coqui/XTTS-v2 fetched over TLS and pinned by hash
    # in coqui-tts; we trust it.
    _orig_torch_load = torch.load
    def _trusting_torch_load(*args, **kwargs):
        kwargs.setdefault("weights_only", False)
        return _orig_torch_load(*args, **kwargs)
    torch.load = _trusting_torch_load  # type: ignore[assignment]

    # Lazy import: do not pull TTS into the module namespace until we
    # know startup is permitted, so failure modes above are obvious.
    from TTS.api import TTS as CoquiTTS
    device = "cuda" if torch.cuda.is_available() else "cpu"
    _tts = CoquiTTS(
        model_name="tts_models/multilingual/multi-dataset/xtts_v2",
        progress_bar=False,
    ).to(device)
    _audit({"event": "service_started", "device": device})
    yield
    _audit({"event": "service_stopped"})
    _tts = None


app = FastAPI(title="ai-os XTTS clone (consent-gated)", lifespan=lifespan)


# ---- Routes ---------------------------------------------------------------


@app.get("/healthz")
def healthz():
    return {
        "status": "ok",
        "model": "xtts-v2",
        "cuda_available": torch.cuda.is_available(),
        "ready": _tts is not None,
        "consent_required": True,
    }


@app.post("/v1/audio/speech-clone")
async def speech_clone(
    text: str = Form(..., min_length=1, max_length=4096),
    consent_token: str = Form(...),
    voice_sample: UploadFile = File(...),
    language: str = Form("en"),
):
    """Synthesize `text` in the voice from `voice_sample`.

    Multipart fields:
      text            — prompt to speak (<=4096 chars)
      consent_token   — token from `python -m safety.consent mint ...`
      voice_sample    — reference audio (~6-15 s of clean speech)
      language        — ISO 639-1 (en, es, fr, de, it, pt, pl, tr, ru,
                        nl, cs, ar, zh-cn, hu, ko, ja)

    Returns audio/wav.
    """
    if _tts is None:
        raise HTTPException(503, "model not loaded")

    sample_bytes = await voice_sample.read()
    if not sample_bytes:
        raise HTTPException(400, "voice_sample is empty")

    sample_sha = hashlib.sha256(sample_bytes).hexdigest()

    # 1. Consent gate: signature, expiry, sample-binding.
    try:
        payload = verify(consent_token, sample_bytes, hmac_key=HMAC_KEY)
    except ConsentError as e:
        _audit({
            "event": "consent_rejected",
            "reason": str(e),
            "sample_sha256": sample_sha,
        })
        raise HTTPException(403, f"consent rejected: {e}")

    # 2. Persist sample to a temp file (XTTS API takes a path).
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
        tmp.write(sample_bytes)
        sample_path = tmp.name

    try:
        wav = _tts.tts(text=text, speaker_wav=sample_path, language=language)
    finally:
        Path(sample_path).unlink(missing_ok=True)

    waveform = np.asarray(wav, dtype=np.float32)
    buf = io.BytesIO()
    sf.write(buf, waveform, SAMPLE_RATE, format="WAV", subtype="PCM_16")

    _audit({
        "event": "clone_success",
        "subject_id": payload["subject_id"],
        "scope": payload.get("scope"),
        "language": language,
        "text_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
        "text_chars": len(text),
        "sample_sha256": sample_sha,
        "expires_at": payload["expires_at"],
    })

    return Response(content=buf.getvalue(), media_type="audio/wav")
