# Curated ComfyUI Workflows

API-format JSON workflows tracked in git so the orchestrator's image-gen
tool has a known set of starting points. Each file is the `prompt` graph
ComfyUI's `POST /prompt` endpoint accepts directly — no UI layout
positions, no editor metadata.

| File | Output | Required model files (drop into `data/comfyui/models/...`) |
|---|---|---|
| [sd15_txt2img.json](sd15_txt2img.json) | 512×512 image | `checkpoints/v1-5-pruned-emaonly.safetensors` (smallest, most-likely-already-present default) |
| [sdxl_txt2img.json](sdxl_txt2img.json) | 1024×1024 image | `checkpoints/sd_xl_base_1.0.safetensors` |
| [flux_dev_txt2img.json](flux_dev_txt2img.json) | 1024×1024 image | `unet/flux1-dev.safetensors`, `clip/t5xxl_fp16.safetensors`, `clip/clip_l.safetensors`, `vae/ae.safetensors` |

Where to download

- **SD 1.5** — `huggingface.co/runwayml/stable-diffusion-v1-5` (file: `v1-5-pruned-emaonly.safetensors`, ~4 GB). Most ComfyUI installs already ship with this. Smallest of the three, fastest to iterate on.
- **SDXL base 1.0** — `huggingface.co/stabilityai/stable-diffusion-xl-base-1.0` (file: `sd_xl_base_1.0.safetensors`).
- **Flux dev** — `huggingface.co/black-forest-labs/FLUX.1-dev` (gated; accept the license).
  - Lighter alternative: Flux schnell (`huggingface.co/black-forest-labs/FLUX.1-schnell`, Apache 2.0, 4-step). Update `unet_name` to `flux1-schnell.safetensors` and `steps` to 4 in `flux_dev_txt2img.json`.
- **T5xxl + CLIP-L for Flux** — `huggingface.co/comfyanonymous/flux_text_encoders` (`t5xxl_fp16.safetensors`, `clip_l.safetensors`).
- **Flux VAE** — `ae.safetensors` is in the FLUX.1-dev repo.

How to use

1. **Through the ComfyUI UI** — open `http://localhost:8188`, use **Load** and pick one of these JSON files. The graph appears on the canvas; press **Queue Prompt**.
2. **Through the orchestrator** (Phase 5 step 3, follow-up commit) — POST a prompt to `/v1/images/generations`; the orchestrator loads the workflow, substitutes your text into the positive-prompt node, randomizes the seed, and forwards to ComfyUI. Generated images land in `data/comfyui/output/` with a `aios_<workflow>_<id>.png` prefix and (Phase 5 step 4) a C2PA manifest.

Conventions

- Positive prompt is at node `"2"` for SD 1.5 / SDXL, node `"4"` for Flux.
- Negative prompt (when applicable) is at node `"3"` for SD 1.5 / SDXL; Flux doesn't use one.
- Seed lives on the sampler-side node (`"5"` for SD 1.5 / SDXL `KSampler`, `"6"` for Flux `RandomNoise`).
- File-name prefix is always `aios_<short-name>`.

Adding a new workflow

1. Build it in the ComfyUI UI.
2. **Save → Save (API Format)**.
3. Drop the JSON here. Document it in the table above.
4. Commit. The orchestrator picks it up at the next request without a rebuild.

## Video (on-demand text-to-video)

| File | Preset | Output | Model files |
|---|---|---|---|
| [wan21_t2v_fast_api.json](wan21_t2v_fast_api.json) | `fast` | 832×480, 81 frames @ 16 fps (~5.06s) | `diffusion_models/wan2.1_t2v_1.3B_fp16.safetensors`, `vae/wan_2.1_vae.safetensors`, shared `text_encoders/umt5_xxl_fp8_e4m3fn_scaled.safetensors` |
| [wan22_t2v_quality_api.json](wan22_t2v_quality_api.json) | `quality` | 1280×704, 81 frames @ 24 fps (~3.38s) | `diffusion_models/wan2.2_ti2v_5B_fp16.safetensors`, `vae/wan2.2_vae.safetensors`, shared text encoder above |

Unlike the image workflows above, these are **fixed** — callers select a
preset name only (`fast` or `quality`); the worker substitutes prompt, seed,
and a job-scoped output prefix into a deep copy and rejects any
caller-supplied workflow, model path, or dimensions. Model filenames are
pinned in [`services/comfyui/video-models.json`](../../services/comfyui/video-models.json)
by exact repository revision and SHA-256 — don't hand-edit either the JSON
graphs or the manifest without updating
[the design spec](../../docs/superpowers/specs/2026-08-02-on-demand-text-to-video-design.md).

Provision the pinned model files with `./ai-stack video-models fast|quality|all`
(no manual download or UI drag-and-drop). See
[docs/GETTING_STARTED.md](../../docs/GETTING_STARTED.md) for the full
end-to-end workflow, including the local C2PA signing identity and API
usage.
