# ComfyUI runtime image — Blackwell (RTX 5090, sm_120) compatible.
# CUDA 12.8 + cuDNN + PyTorch cu128.
#
# This image is a thin runner: it bundles the Python+CUDA+PyTorch stack
# but expects the ComfyUI source tree to be supplied via the bind mount
# at /comfyui (configured in compose/gpu.yml). That preserves the existing
# layout in data/comfyui/ — no migration of weights / workflows / custom
# nodes required for the rebuild.
#
# The container only ever joins the internal, no-egress generation-network
# (see compose/gpu.yml) — it has no route to PyPI/GitHub in either `comfy`
# or `video` mode. entrypoint.sh still best-effort-installs each custom
# node's requirements.txt at startup, but on this network that call always
# fails closed (logged, non-fatal) unless the package is already pre-baked
# here. ComfyUI's own core deps below MUST be complete and versions must
# track data/comfyui/ComfyUI/requirements.txt, or ComfyUI itself won't
# import. A custom node that needs something beyond this list will not
# work under `video`; install it into the image explicitly if needed.

FROM nvidia/cuda:12.8.0-cudnn-runtime-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1

RUN apt-get update \
 && apt-get install -y --no-install-recommends \
        python3.11 python3-pip python3.11-venv python3.11-dev \
        libpython3.11 \
        ffmpeg libgl1 libglib2.0-0 \
        git ca-certificates build-essential \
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

# Mirrors data/comfyui/ComfyUI/requirements.txt exactly (minus torch/
# torchvision/torchaudio/av, pinned separately above/below). No network
# route exists at runtime to fall back on for any of these.
RUN pip install --no-cache-dir \
        comfyui-frontend-package==1.38.13 \
        comfyui-workflow-templates==0.8.31 \
        comfyui-embedded-docs==0.4.0 \
        torchsde \
        'numpy>=1.25.0' \
        einops 'transformers>=4.50.3' 'tokenizers>=0.13.3' sentencepiece \
        'safetensors>=0.4.2' 'aiohttp>=3.11.8' 'yarl>=1.18.0' \
        pyyaml Pillow scipy tqdm psutil requests \
        alembic SQLAlchemy \
        'comfy-kitchen>=0.2.7' 'comfy-aimdo>=0.1.7' \
        kornia spandrel soundfile pydantic pydantic-settings

# Most-recent av on PyPI may want CUDA-13; keep it separate so a future
# pin doesn't fight the cu128 chain.
RUN pip install --no-cache-dir 'av>=14.2.0'

COPY entrypoint.sh /usr/local/bin/comfyui-launch
RUN chmod +x /usr/local/bin/comfyui-launch

WORKDIR /comfyui
EXPOSE 8188
CMD ["comfyui-launch"]
