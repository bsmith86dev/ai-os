# Curated ComfyUI Workflows

API-format JSON workflows tracked in git so the orchestrator's image-gen
tool has a known set of starting points. Each file is the `prompt` graph
ComfyUI's `POST /prompt` endpoint accepts directly — no UI layout
positions, no editor metadata.

| File | Output | Required model files (drop into `data/comfyui/models/...`) |
|---|---|---|
| [sdxl_txt2img.json](sdxl_txt2img.json) | 1024×1024 image | `checkpoints/sd_xl_base_1.0.safetensors` |
| [flux_dev_txt2img.json](flux_dev_txt2img.json) | 1024×1024 image | `unet/flux1-dev.safetensors`, `clip/t5xxl_fp16.safetensors`, `clip/clip_l.safetensors`, `vae/ae.safetensors` |

Where to download

- **SDXL base 1.0** — `huggingface.co/stabilityai/stable-diffusion-xl-base-1.0` (file: `sd_xl_base_1.0.safetensors`).
- **Flux dev** — `huggingface.co/black-forest-labs/FLUX.1-dev` (gated; accept the license).
  - Lighter alternative: Flux schnell (`huggingface.co/black-forest-labs/FLUX.1-schnell`, Apache 2.0, 4-step). Update `unet_name` to `flux1-schnell.safetensors` and `steps` to 4 in `flux_dev_txt2img.json`.
- **T5xxl + CLIP-L for Flux** — `huggingface.co/comfyanonymous/flux_text_encoders` (`t5xxl_fp16.safetensors`, `clip_l.safetensors`).
- **Flux VAE** — `ae.safetensors` is in the FLUX.1-dev repo.

How to use

1. **Through the ComfyUI UI** — open `http://localhost:8188`, use **Load** and pick one of these JSON files. The graph appears on the canvas; press **Queue Prompt**.
2. **Through the orchestrator** (Phase 5 step 3, follow-up commit) — POST a prompt to `/v1/images/generations`; the orchestrator loads the workflow, substitutes your text into the positive-prompt node, randomizes the seed, and forwards to ComfyUI. Generated images land in `data/comfyui/output/` with a `aios_<workflow>_<id>.png` prefix and (Phase 5 step 4) a C2PA manifest.

Conventions

- Positive prompt is always at node `"4"` for Flux, `"2"` for SDXL.
- Negative prompt (when applicable) is at node `"3"` for SDXL; Flux doesn't use one.
- Seed lives on the sampler-side node (`"5"` for SDXL `KSampler`, `"6"` for Flux `RandomNoise`).
- File-name prefix is always `aios_<short-name>`.

Adding a new workflow

1. Build it in the ComfyUI UI.
2. **Save → Save (API Format)**.
3. Drop the JSON here. Document it in the table above.
4. Commit. The orchestrator picks it up at the next request without a rebuild.
