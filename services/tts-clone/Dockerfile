# XTTS-v2 voice cloning service for ai-os. Consent-gated.
# Build context is the repo root so we can copy safety/consent.py.
#
# License note: Coqui XTTS-v2 ships under the Coqui Public Model License
# (CPML, non-commercial). COQUI_TOS_AGREED=1 acknowledges the license at
# model download time. This image is for personal/local use only.

FROM nvidia/cuda:12.8.0-cudnn-runtime-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    COQUI_TOS_AGREED=1

RUN apt-get update \
 && apt-get install -y --no-install-recommends \
        python3.11 python3-pip python3.11-venv \
        libpython3.11 \
        ffmpeg espeak-ng libsndfile1 \
        ca-certificates git \
 && rm -rf /var/lib/apt/lists/* \
 && ln -sf /usr/bin/python3.11 /usr/local/bin/python3 \
 && ln -sf /usr/bin/python3.11 /usr/local/bin/python
# Note: libpython3.11 is required by torchcodec's libtorchcodec_*4.so
# (the FFmpeg-4 variant — the only one that matches Ubuntu 22.04's
# bundled ffmpeg). The bare `python3.11` package does NOT ship the
# shared library .so.1.0 that torchcodec dlopens.

WORKDIR /app

COPY services/tts-clone/requirements.txt ./requirements.txt
# Install torch + torchaudio + torchvision together from the cu128 index
# BEFORE the rest of requirements. coqui-tts depends on torchaudio; if we
# don't pre-install it from cu128, the resolver pulls torchaudio's PyPI
# wheel (built against CUDA 13) and the container fails at startup with
# `libcudart.so.13: cannot open shared object file`.
#
# torchcodec is required separately: PyTorch 2.7+ removed torchaudio's
# built-in audio decoders and now delegates to torchcodec. Without it,
# any torchaudio.load() call (which coqui-tts uses to read the speaker
# reference) raises ImportError mid-inference.
RUN python -m pip install --upgrade pip \
 && pip install --no-cache-dir \
        torch torchaudio torchvision \
        --index-url https://download.pytorch.org/whl/cu128 \
 && pip install --no-cache-dir torchcodec \
 && pip install --no-cache-dir -r requirements.txt

# Vendored consent module (kept in lockstep with safety/consent.py at repo root).
COPY safety/consent.py ./consent.py
COPY services/tts-clone/app.py ./app.py

EXPOSE 8000
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]
