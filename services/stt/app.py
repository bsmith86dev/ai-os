"""STT service — faster-whisper behind a FastAPI proxy.

Exposes an OpenAI-compatible /v1/audio/transcriptions endpoint so any
client that already speaks the Whisper API works without changes.

Streaming WebSocket support is intentionally deferred to a follow-up;
this service is the file-upload MVP.
"""
from __future__ import annotations

import os
import tempfile
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from faster_whisper import WhisperModel

MODEL_NAME = os.getenv("WHISPER_MODEL", "large-v3")
DEVICE = os.getenv("WHISPER_DEVICE", "cuda")
COMPUTE_TYPE = os.getenv("WHISPER_COMPUTE", "float16")
DOWNLOAD_ROOT = os.getenv("HF_HOME", "/cache")

_model: WhisperModel | None = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global _model
    _model = WhisperModel(
        MODEL_NAME,
        device=DEVICE,
        compute_type=COMPUTE_TYPE,
        download_root=DOWNLOAD_ROOT,
    )
    yield
    _model = None


app = FastAPI(title="ai-os STT", lifespan=lifespan)


@app.get("/healthz")
def healthz():
    return {
        "status": "ok",
        "model": MODEL_NAME,
        "device": DEVICE,
        "compute_type": COMPUTE_TYPE,
        "ready": _model is not None,
    }


@app.post("/v1/audio/transcriptions")
async def transcribe(
    file: UploadFile = File(...),
    language: str | None = Form(None),
    response_format: str = Form("json"),
    temperature: float = Form(0.0),
):
    """OpenAI-compatible transcription endpoint.

    Accepts any audio format ffmpeg can decode (wav, mp3, m4a, ogg, ...).
    Returns either {"text": ...} JSON or plain text per `response_format`.
    """
    if _model is None:
        raise HTTPException(503, "model not loaded")

    suffix = Path(file.filename or "audio").suffix or ".wav"
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
        tmp.write(await file.read())
        tmp_path = tmp.name

    try:
        segments, info = _model.transcribe(
            tmp_path,
            language=language,
            beam_size=5,
            temperature=temperature,
            vad_filter=True,
        )
        segments = list(segments)
        text = " ".join(s.text.strip() for s in segments)
    finally:
        Path(tmp_path).unlink(missing_ok=True)

    if response_format == "text":
        return text
    if response_format == "verbose_json":
        return {
            "text": text,
            "language": info.language,
            "language_probability": info.language_probability,
            "duration": info.duration,
            "segments": [
                {"start": s.start, "end": s.end, "text": s.text.strip()}
                for s in segments
            ],
        }
    return {
        "text": text,
        "language": info.language,
        "language_probability": info.language_probability,
        "duration": info.duration,
    }
