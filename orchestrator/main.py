import os
import json
import requests
from fastapi import FastAPI
from pydantic import BaseModel
from memory import init_qdrant
from tools import generate_image
from gpu_controller import GPUTrafficController


# ==================================================
# Environment Configuration
# ==================================================

OLLAMA = os.getenv("OLLAMA_BASE", "http://ai-ollama:11434")
VISION_BASE = os.getenv("VISION_BASE", "http://ai-vision:8000")

gpu = GPUTrafficController()

app = FastAPI()


# ==================================================
# Request Model
# ==================================================

class ChatRequest(BaseModel):
    model: str
    messages: list


# ==================================================
# Startup Hook
# ==================================================

@app.on_event("startup")
def startup_event():
    init_qdrant()


# ==================================================
# OpenAI-Compatible Chat Endpoint
# ==================================================

@app.post("/v1/chat/completions")
async def chat(req: ChatRequest):

    if not req.messages:
        return openai_response("No messages provided.")

    user_message = req.messages[-1]["content"]

    # --------------------------------------------------
    # Image Tool Routing
    # --------------------------------------------------

    if "generate image" in user_message.lower():
        try:
            result = generate_image(user_message)
            return openai_response(f"Image job submitted successfully:\n{result}")
        except Exception as e:
            return openai_response(f"Image generation failed: {str(e)}")

    # --------------------------------------------------
    # Model Router
    # --------------------------------------------------

    model_lower = req.model.lower()

    if "vision" in model_lower:
        return route_vision(req)

    elif "coder" in model_lower:
        return route_coder(req)

    else:
        return route_reasoning(req)


# ==================================================
# LLM Reasoning Route (Ollama DeepSeek)
# ==================================================

def route_reasoning(req: ChatRequest):

    try:
        with gpu.acquire("LLM"):
            r = requests.post(
                f"{OLLAMA}/api/chat",
                json={
                    "model": "qwen2.5:14b",
                    "messages": req.messages,
                    "stream": False
                },
                timeout=180
            )

        if r.status_code != 200:
            return openai_response(f"Model error: {r.text}")

        # Ollama sometimes returns multiple JSON lines
        raw = r.text.strip()
        lines = raw.split("\n")
        last_json = lines[-1]

        data = json.loads(last_json)

        content = data.get("message", {}).get("content", "No response content.")

        return openai_response(content)

    except requests.exceptions.Timeout:
        return openai_response("Model request timed out.")

    except Exception as e:
        return openai_response(f"Unexpected error: {str(e)}")


# ==================================================
# Vision Route (vLLM OpenAI-Compatible)
# ==================================================

def route_vision(req: ChatRequest):

    try:
        with gpu.acquire("VISION"):
            r = requests.post(
                f"{VISION_BASE}/v1/chat/completions",
                json={
                    "model": "Qwen/Qwen2.5-VL-7B-Instruct",
                    "messages": req.messages
                },
                timeout=300
            )

        if r.status_code != 200:
            return openai_response(f"Vision model error: {r.text}")

        return r.json()

    except Exception as e:
        return openai_response(f"Vision routing failed: {str(e)}")


# ==================================================
# Coder Route (Qwen Coder via Ollama)
# ==================================================

def route_coder(req: ChatRequest):

    try:
        with gpu.acquire("LLM"):
            r = requests.post(
                f"{OLLAMA}/api/chat",
                json={
                    "model": "qwen2.5-coder:7b",
                    "messages": req.messages,
                    "stream": False
                },
                timeout=180
            )

        if r.status_code != 200:
            return openai_response(f"Coder model error: {r.text}")

        raw = r.text.strip()
        lines = raw.split("\n")
        last_json = lines[-1]

        data = json.loads(last_json)

        content = data.get("message", {}).get("content", "No response content.")

        return openai_response(content)

    except Exception as e:
        return openai_response(f"Coder routing failed: {str(e)}")


# ==================================================
# OpenAI Response Formatter
# ==================================================

def openai_response(content: str):
    return {
        "choices": [
            {
                "message": {
                    "role": "assistant",
                    "content": content
                }
            }
        ]
    }
