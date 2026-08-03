# ComfyUI runtime image — Blackwell (RTX 5090, sm_120) compatible.
# CUDA 12.8 + cuDNN + PyTorch cu128.
#
# This image is a thin runner: it bundles the Python+CUDA+PyTorch stack
# but expects the ComfyUI source tree to be supplied via the bind mount
# at /comfyui (configured in compose/gpu.yml). That preserves the existing
# layout in data/comfyui/ — no migration of weights / workflows / custom
# nodes required for the rebuild.
#
# Custom nodes' Python deps are installed at startup by entrypoint.sh on
# a best-effort basis. If a custom node fails to import, install it
# explicitly inside the running container with `docker exec ai-comfyui pip install ...`.

FROM nvidia/cuda:12.8.0-cudnn-runtime-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1

RUN apt-get update \
 && apt-get install -y --no-install-recommends \
        python3.11 python3-pip python3.11-venv \
        libpython3.11 \
        ffmpeg libgl1 libglib2.0-0 \
        git ca-certificates \
 && rm -rf /var/lib/apt/lists/* \
 && ln -sf /usr/bin/python3.11 /usr/local/bin/python3 \
 && ln -sf /usr/bin/python3.11 /usr/local/bin/python

# cu128 PyTorch (torch + torchvision + torchaudio) — required for sm_120.
# Pinned exact versions: install before ComfyUI's own deps so dependency
# resolution doesn't pull the PyPI default (CUDA-13) wheel for
# torchvision / torchaudio, and doesn't silently drift to an untested
# release. Do not add xformers/flash-attention/SageAttention or another
# fused extension until an explicit sm_120 compatibility test passes.
RUN python -m pip install --upgrade pip \
 && pip install --no-cache-dir \
        torch==2.7.0 torchvision==0.22.0 torchaudio==2.7.0 \
        --index-url https://download.pytorch.org/whl/cu128

# Common ComfyUI Python dependencies (mirrors upstream requirements.txt
# for recent ComfyUI). Custom nodes still bring their own deps; the
# entrypoint best-effort-installs whatever the bind-mounted source ships
# in its requirements.txt.
RUN pip install --no-cache-dir \
        einops transformers tokenizers sentencepiece safetensors \
        aiohttp yarl pyyaml Pillow scipy tqdm psutil \
        kornia spandrel soundfile pydantic pydantic-settings

# Most-recent av on PyPI may want CUDA-13; keep it separate so a future
# pin doesn't fight the cu128 chain.
RUN pip install --no-cache-dir 'av>=14.2.0'

COPY entrypoint.sh /usr/local/bin/comfyui-launch
RUN chmod +x /usr/local/bin/comfyui-launch

WORKDIR /comfyui
EXPOSE 8188
CMD ["comfyui-launch"]
