"""Orchestrator: thin OpenAI-compatible facade in front of LiteLLM.

LiteLLM (ai-litellm:4000) handles the actual model routing — Ollama for
local LLMs, vLLM for vision, optional cloud passthrough. The orchestrator's
remaining responsibilities are:

  1. Pick the right LiteLLM model based on the incoming request.
  2. Wrap each call in the GPU traffic controller so heavy-VRAM services
     (ComfyUI, vLLM-VL) are evicted/restored as needed.
  3. Sniff for the `generate image` tool keyword and shortcut to ComfyUI.
"""
import os

import requests
from fastapi import FastAPI
from pydantic import BaseModel

from gpu_controller import GPUTrafficController
from memory import init_qdrant
from tools import generate_image

LITELLM_BASE = os.getenv("LITELLM_BASE", "http://ai-litellm:4000")
LITELLM_MASTER_KEY = os.getenv("LITELLM_MASTER_KEY", "")

gpu = GPUTrafficController()
app = FastAPI()


class ChatRequest(BaseModel):
    model: str
    messages: list


@app.on_event("startup")
def startup_event():
    init_qdrant()


@app.get("/healthz")
def healthz():
    return {"status": "ok"}


@app.post("/v1/chat/completions")
async def chat(req: ChatRequest):
    if not req.messages:
        return openai_response("No messages provided.")

    last = req.messages[-1]
    user_message = last.get("content", "") if isinstance(last, dict) else ""

    if "generate image" in user_message.lower():
        try:
            result = generate_image(user_message)
            return openai_response(f"Image job submitted successfully:\n{result}")
        except Exception as e:
            return openai_response(f"Image generation failed: {e}")

    model_lower = req.model.lower()
    if "vision" in model_lower:
        return route("local-vision", req.messages, gpu_lane="VISION", timeout=300)
    if "coder" in model_lower:
        return route("local-coder", req.messages, gpu_lane="LLM")
    return route("local-llm", req.messages, gpu_lane="LLM")


def route(model: str, messages: list, gpu_lane: str = "LLM", timeout: int = 180):
    headers = {"Content-Type": "application/json"}
    if LITELLM_MASTER_KEY:
        headers["Authorization"] = f"Bearer {LITELLM_MASTER_KEY}"

    try:
        with gpu.acquire(gpu_lane):
            r = requests.post(
                f"{LITELLM_BASE}/v1/chat/completions",
                json={"model": model, "messages": messages, "stream": False},
                headers=headers,
                timeout=timeout,
            )
    except requests.exceptions.Timeout:
        return openai_response(f"Model request timed out ({model}).")
    except Exception as e:
        return openai_response(f"Routing failed ({model}): {e}")

    if r.status_code != 200:
        return openai_response(f"Model error ({model}): {r.status_code} {r.text[:500]}")

    return r.json()


def openai_response(content: str):
    return {
        "choices": [
            {"message": {"role": "assistant", "content": content}}
        ]
    }
