"""Detection service — Florence-2 behind FastAPI.

One model, many tasks: caption / detailed_caption / OD / OCR /
phrase_grounding / region_proposal / dense_caption. The /v1/detect
endpoint takes an image + a task name (friendly alias or raw Florence
tag) and returns the post-processed result.

Model weights pull from Hugging Face on first start into the bind-mounted
hf-cache/, so subsequent restarts are fast.
"""
from __future__ import annotations

import io
import os
from contextlib import asynccontextmanager
from typing import Any

import torch
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from PIL import Image
from transformers import AutoModelForCausalLM, AutoProcessor

MODEL_NAME = os.getenv("FLORENCE_MODEL", "microsoft/Florence-2-base")
DEVICE = os.getenv("FLORENCE_DEVICE", "cuda")
DTYPE_STR = os.getenv("FLORENCE_DTYPE", "float16")
CACHE_DIR = os.getenv("HF_HOME", "/cache")

_DTYPES = {
    "float16": torch.float16,
    "bfloat16": torch.bfloat16,
    "float32": torch.float32,
}

# Friendly task names -> Florence-2 task tokens. Raw `<TAG>` form is also
# accepted (pass-through). Documented in the /healthz response.
TASK_ALIASES: dict[str, str] = {
    "caption":               "<CAPTION>",
    "detailed_caption":      "<DETAILED_CAPTION>",
    "more_detailed_caption": "<MORE_DETAILED_CAPTION>",
    "od":                    "<OD>",
    "detect":                "<OD>",
    "ocr":                   "<OCR>",
    "ocr_with_region":       "<OCR_WITH_REGION>",
    "ground":                "<CAPTION_TO_PHRASE_GROUNDING>",
    "phrase_grounding":      "<CAPTION_TO_PHRASE_GROUNDING>",
    "region_proposal":       "<REGION_PROPOSAL>",
    "dense_caption":         "<DENSE_REGION_CAPTION>",
}

_model: Any = None
_processor: Any = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global _model, _processor
    dtype = _DTYPES.get(DTYPE_STR, torch.float16)
    # Florence-2's pinned trust_remote_code modeling file does not declare
    # `_supports_sdpa`, which newer transformers (>=4.46) probe during
    # from_pretrained. Forcing attn_implementation="eager" skips the SDPA
    # dispatch path entirely. Eager attention is a no-op slowdown for
    # Florence-2-base (sub-second inference regardless on a 5090).
    _model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        trust_remote_code=True,
        torch_dtype=dtype,
        attn_implementation="eager",
        cache_dir=CACHE_DIR,
    ).to(DEVICE)
    _processor = AutoProcessor.from_pretrained(
        MODEL_NAME,
        trust_remote_code=True,
        cache_dir=CACHE_DIR,
    )
    yield
    _model = None
    _processor = None


app = FastAPI(title="ai-os Florence-2 detection", lifespan=lifespan)


@app.get("/healthz")
def healthz():
    return {
        "status": "ok",
        "model": MODEL_NAME,
        "device": DEVICE,
        "dtype": DTYPE_STR,
        "cuda_available": torch.cuda.is_available(),
        "ready": _model is not None and _processor is not None,
        "supported_tasks": sorted(TASK_ALIASES.keys()),
    }


def _resolve_task(task: str) -> str:
    """Accept either a friendly alias or a raw Florence-2 tag."""
    if task.startswith("<") and task.endswith(">"):
        return task
    resolved = TASK_ALIASES.get(task.lower())
    if not resolved:
        raise HTTPException(
            400,
            f"unknown task {task!r}. Valid aliases: "
            f"{sorted(TASK_ALIASES.keys())}",
        )
    return resolved


@app.post("/v1/detect")
async def detect(
    image: UploadFile = File(...),
    task: str = Form("caption"),
    text_input: str = Form(""),
    max_new_tokens: int = Form(1024),
    num_beams: int = Form(3),
):
    """Run a Florence-2 task on `image`.

    Form fields:
      image           the image file (any format Pillow can decode)
      task            friendly name (caption, detect, ocr, ground, ...)
                      OR a raw Florence-2 tag (<OD>, <CAPTION>, ...)
      text_input      required for `ground` / phrase grounding; ignored otherwise
      max_new_tokens  generation cap (default 1024)
      num_beams       beam-search width (default 3; 1 = greedy)

    Returns:
      {
        "task":       "<resolved Florence-2 tag>",
        "result":     <task-specific dict; e.g. {bboxes: [...], labels: [...]}>,
        "raw_text":   <model's raw decoded output>,
        "image_size": {"width": W, "height": H}
      }
    """
    if _model is None or _processor is None:
        raise HTTPException(503, "model not loaded")

    blob = await image.read()
    if not blob:
        raise HTTPException(400, "empty image upload")
    try:
        img = Image.open(io.BytesIO(blob)).convert("RGB")
    except Exception as e:
        raise HTTPException(400, f"could not decode image: {e}")

    task_tag = _resolve_task(task)
    # Phrase grounding appends user text after the task tag.
    prompt = task_tag + (text_input or "")

    dtype = _DTYPES.get(DTYPE_STR, torch.float16)
    inputs = _processor(text=prompt, images=img, return_tensors="pt").to(DEVICE, dtype)

    with torch.inference_mode():
        generated_ids = _model.generate(
            input_ids=inputs["input_ids"],
            pixel_values=inputs["pixel_values"],      
            max_new_tokens=1024,
            num_beams=1,
            do_sample=False,
            use_cache=False,
     )   

    generated_text = _processor.batch_decode(generated_ids, skip_special_tokens=False)[0]
    parsed = _processor.post_process_generation(
        generated_text,
        task=task_tag,
        image_size=(img.width, img.height),
    )

    return {
        "task": task_tag,
        "result": parsed.get(task_tag, parsed),
        "raw_text": generated_text,
        "image_size": {"width": img.width, "height": img.height},
    }
