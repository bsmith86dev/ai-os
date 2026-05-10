# Florence-2 detection service for ai-os.
# CUDA 12.8 + cuDNN base for Blackwell (RTX 5090, sm_120) compatibility.
# Florence-2 is ~470 MB (base) to ~1.6 GB (large); both fit alongside the
# rest of the GPU stack with plenty of VRAM headroom on a 5090.

FROM nvidia/cuda:12.8.0-cudnn-runtime-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1

RUN apt-get update \
 && apt-get install -y --no-install-recommends \
        python3.11 python3-pip python3.11-venv \
        libpython3.11 \
        ca-certificates git \
 && rm -rf /var/lib/apt/lists/* \
 && ln -sf /usr/bin/python3.11 /usr/local/bin/python3 \
 && ln -sf /usr/bin/python3.11 /usr/local/bin/python

WORKDIR /app

COPY requirements.txt .
# Install torch + torchvision from the cu128 index BEFORE other deps so
# the resolver doesn't replace torchvision with a CUDA-13 PyPI wheel
# (same trap as the XTTS service hit).
RUN python -m pip install --upgrade pip \
 && pip install --no-cache-dir \
        torch torchvision \
        --index-url https://download.pytorch.org/whl/cu128 \
 && pip install --no-cache-dir -r requirements.txt

COPY app.py .

EXPOSE 8000
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]
