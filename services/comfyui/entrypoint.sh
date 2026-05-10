#!/bin/sh
# Locate the bind-mounted ComfyUI source, install its requirements
# with cu128 torch chain pinned via a constraints file, and exec main.py.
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

# Pin the cu128 torch chain so subsequent pip installs (ComfyUI's own
# requirements + custom_nodes/*/requirements.txt) cannot replace
# torch/torchvision/torchaudio with a CUDA-13 PyPI wheel. The constraints
# file stays alive for this container's lifetime.
echo "[entrypoint] pinning cu128 torch chain via constraints file" >&2
{
    python -c 'import torch;       print(f"torch=={torch.__version__}")'
    python -c 'import torchvision; print(f"torchvision=={torchvision.__version__}")'
    python -c 'import torchaudio;  print(f"torchaudio=={torchaudio.__version__}")'
} > /tmp/torch.constraints
cat /tmp/torch.constraints >&2

# Install ComfyUI's own requirements WITH transitive deps. Without --no-deps
# we get mako (alembic), urllib3 (Manager prestart), trampoline (torchsde),
# etc. — which are missing from a `pip install --no-deps` pass.
if [ -f requirements.txt ]; then
    echo "[entrypoint] installing ComfyUI requirements.txt" >&2
    pip install --no-cache-dir --constraint /tmp/torch.constraints -r requirements.txt \
        || echo "[entrypoint] ComfyUI requirements install had errors (continuing)" >&2
fi

# Custom nodes (ComfyUI-Manager, etc.) often ship their own requirements.txt.
# Install each best-effort, constrained to the cu128 torch chain.
if [ -d custom_nodes ]; then
    for req in custom_nodes/*/requirements.txt; do
        [ -f "$req" ] || continue
        echo "[entrypoint] installing $req" >&2
        pip install --no-cache-dir --constraint /tmp/torch.constraints -r "$req" \
            || echo "[entrypoint] $req had errors (continuing)" >&2
    done
fi

exec python main.py --listen 0.0.0.0 --port 8188 "$@"
