"""TTS service — Kokoro-82M behind a FastAPI proxy.

Exposes an OpenAI-compatible /v1/audio/speech endpoint plus /healthz
and /v1/voices. The model is small (~330 MB) and fast on a single
RTX-class GPU; it stays resident alongside other services without
GPU controller wiring.

Voice cloning (XTTS-v2) is intentionally NOT in this service.
A separate service, gated on CONSENT_VOICE_CLONE and a per-subject
consent token, will host that capability.
"""
from __future__ import annotations

import io
import os
from contextlib import asynccontextmanager

import numpy as np
import soundfile as sf
import torch
from fastapi import FastAPI, HTTPException
from fastapi.responses import Response
from kokoro import KPipeline
from pydantic import BaseModel, Field

LANG_CODE = os.getenv("KOKORO_LANG", "a")  # a = American English, b = British
DEFAULT_VOICE = os.getenv("KOKORO_VOICE", "af_bella")
SAMPLE_RATE = 24000

# OpenAI voice names mapped to a reasonable Kokoro equivalent so clients
# that hardcode the OpenAI vocabulary work without modification.
OPENAI_TO_KOKORO_VOICE = {
    "alloy":   "af_bella",
    "echo":    "am_michael",
    "fable":   "bm_fable",
    "onyx":    "am_onyx",
    "nova":    "af_nova",
    "shimmer": "af_sky",
}

_pipeline: KPipeline | None = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global _pipeline
    _pipeline = KPipeline(lang_code=LANG_CODE)
    yield
    _pipeline = None


app = FastAPI(title="ai-os TTS (Kokoro)", lifespan=lifespan)


class SpeechRequest(BaseModel):
    model: str = "kokoro"        # ignored; we have one model
    input: str = Field(..., min_length=1, max_length=4096)
    voice: str = DEFAULT_VOICE
    response_format: str = "wav"
    speed: float = Field(1.0, ge=0.5, le=2.0)


@app.get("/healthz")
def healthz():
    return {
        "status": "ok",
        "model": "kokoro-82m",
        "lang_code": LANG_CODE,
        "default_voice": DEFAULT_VOICE,
        "cuda_available": torch.cuda.is_available(),
        "ready": _pipeline is not None,
    }


@app.get("/v1/voices")
def list_voices():
    """Voices Kokoro 0.9.x ships with, plus the OpenAI alias mapping."""
    return {
        "kokoro": [
            # American female
            "af_alloy", "af_aoede", "af_bella", "af_heart", "af_jessica",
            "af_kore", "af_nicole", "af_nova", "af_river", "af_sarah", "af_sky",
            # American male
            "am_adam", "am_echo", "am_eric", "am_fenrir", "am_liam",
            "am_michael", "am_onyx", "am_puck", "am_santa",
            # British female
            "bf_alice", "bf_emma", "bf_isabella", "bf_lily",
            # British male
            "bm_daniel", "bm_fable", "bm_george", "bm_lewis",
        ],
        "openai_aliases": OPENAI_TO_KOKORO_VOICE,
    }


@app.post("/v1/audio/speech")
def speech(req: SpeechRequest):
    """OpenAI-compatible TTS endpoint. Returns raw WAV bytes."""
    if _pipeline is None:
        raise HTTPException(503, "model not loaded")

    if req.response_format != "wav":
        raise HTTPException(
            400,
            f"unsupported response_format: {req.response_format} "
            "(this service emits wav only)",
        )

    voice = OPENAI_TO_KOKORO_VOICE.get(req.voice, req.voice)

    chunks: list[np.ndarray] = []
    for _, _, audio in _pipeline(req.input, voice=voice, speed=req.speed):
        if isinstance(audio, torch.Tensor):
            audio = audio.detach().cpu().numpy()
        chunks.append(audio.astype(np.float32))

    if not chunks:
        raise HTTPException(400, "no audio generated (empty input?)")

    waveform = np.concatenate(chunks)

    buf = io.BytesIO()
    sf.write(buf, waveform, SAMPLE_RATE, format="WAV", subtype="PCM_16")
    return Response(content=buf.getvalue(), media_type="audio/wav")
