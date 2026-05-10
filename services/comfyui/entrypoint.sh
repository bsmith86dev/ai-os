#!/bin/sh
# Locate the bind-mounted ComfyUI source, install its requirements
# best-effort, and exec main.py.
#
# Two supported layouts (chosen automatically):
#   /comfyui/main.py            — flat install at the mount root
#   /comfyui/ComfyUI/main.py    — install nested one level (existing
#                                  data/comfyui/ContentUI layout)

set -eu

if [ -f /comfyui/main.py ]; then
    APP_DIR=/comfyui
elif [ -f /comfyui/ComfyUI/main.py ]; then
    APP_DIR=/comfyui/ComfyUI
else
    cat >&2 <<'EOF'
ERROR: ComfyUI main.py was not found at /comfyui or /comfyui/ComfyUI.

The image expects the ComfyUI source tree to be supplied via the bind
mount declared in compose/gpu.yml (./data/comfyui:/comfyui).

Either:
  (a) clone ComfyUI into ./data/comfyui/  on the host:
        git clone https://github.com/comfyanonymous/ComfyUI \
            ./data/comfyui/ComfyUI
  (b) point the bind mount at an existing install.
EOF
    exit 1
fi

cd "$APP_DIR"

# Best-effort install of the source's own requirements. Skipping deps
# avoids overwriting the cu128 torch/torchvision/torchaudio we baked
# into the image.
if [ -f requirements.txt ]; then
    pip install --no-cache-dir --no-deps -r requirements.txt 2>/dev/null \
        || echo "[entrypoint] requirements.txt install non-fatal failures (continuing)" >&2
fi

exec python main.py --listen 0.0.0.0 --port 8188 "$@"
