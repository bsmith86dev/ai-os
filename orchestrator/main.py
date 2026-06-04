"""Orchestrator: thin OpenAI-compatible facade in front of LiteLLM.

LiteLLM (ai-litellm:4000) handles the actual model routing — Ollama for
local LLMs, vLLM for vision, optional cloud passthrough. The orchestrator's
remaining responsibilities are:

  1. Pick the right LiteLLM model based on the incoming request.
  2. Wrap each call in the GPU traffic controller so heavy-VRAM services
     (ComfyUI, vLLM-VL) are evicted/restored as needed.
  3. Sniff for the `generate image` tool keyword and shortcut to ComfyUI.
  4. Bridge audio: STT → LLM → TTS in one /v1/voice/turn call.
  5. Host pydantic-ai agents at /v1/agents/{name}/run (Phase 4).
  6. Record every chat / agent turn to episodic memory (Phase 4, step 3b).
"""
import base64
import json
import os
import time

import requests
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import Response, StreamingResponse
from pydantic import BaseModel

from agents import AGENTS
from gpu_controller import GPUTrafficController
from memory import init_qdrant, log_event, recent_turns, record_turn, tail_events
from permissions import PermissionDenied
from tools import generate_image

LITELLM_BASE = os.getenv("LITELLM_BASE", "http://ai-litellm:4000")
LITELLM_MASTER_KEY = os.getenv("LITELLM_MASTER_KEY", "")
STT_BASE = os.getenv("STT_BASE", "http://ai-stt:8000")
TTS_BASE = os.getenv("TTS_BASE", "http://ai-tts:8000")
RAG_BASE = os.getenv("RAG_BASE", "http://ai-rag-worker:9001")
DETECT_BASE = os.getenv("DETECT_BASE", "http://ai-detect:8000")

gpu = GPUTrafficController()
app = FastAPI()


class ChatRequest(BaseModel):
    model: str
    messages: list
    stream: bool = False


@app.on_event("startup")
def startup_event():
    init_qdrant()
    log_event("orchestrator_started")


@app.on_event("shutdown")
def shutdown_event():
    log_event("orchestrator_stopped")


@app.get("/healthz")
def healthz():
    return {"status": "ok"}


@app.post("/v1/chat/completions")
async def chat(req: ChatRequest):
    user_message = ""
    if req.messages:
        last = req.messages[-1]
        if isinstance(last, dict):
            content = last.get("content", "") or ""
            if isinstance(content, list):
                user_message = " ".join(
                    p.get("text", "") for p in content
                    if isinstance(p, dict) and p.get("type") == "text"
                )
            else:
                user_message = content

    t0 = time.perf_counter()
    response = await _chat_dispatch(req, user_message)

    if isinstance(response, StreamingResponse):
        return response

    latency_ms = int((time.perf_counter() - t0) * 1000)

    record_turn(
        kind="chat",
        actor="user",
        model=req.model,
        input_text=user_message,
        output_text=_response_text(response),
        latency_ms=latency_ms,
    )
    return response


def _has_image(messages: list) -> bool:
    """True if any message includes an OpenAI-format image_url content part."""
    for msg in messages:
        if not isinstance(msg, dict):
            continue
        content = msg.get("content")
        if not isinstance(content, list):
            continue
        for part in content:
            if isinstance(part, dict) and part.get("type") == "image_url":
                return True
    return False


async def _chat_dispatch(req: ChatRequest, user_message: str):
    if not req.messages:
        return openai_response("No messages provided.")

    if "generate image" in user_message.lower():
        # Strip a leading trigger phrase if present: "generate image: <X>" -> "<X>"
        if ":" in user_message:
            actual_prompt = user_message.split(":", 1)[1].strip()
        else:
            actual_prompt = user_message
        try:
            result = generate_image(actual_prompt)
            n = len(result["files"])
            urls = ", ".join(result["view_urls"])
            return openai_response(
                f"Generated {n} image(s) via {result['workflow']} (seed {result['seed']}): {urls}"
            )
        except Exception as e:
            return openai_response(f"Image generation failed: {e}")

    # Any attached image forces the vision lane, even if the user picked a
    # text-only model — otherwise the image is silently dropped by Ollama.
    # respond_as preserves the caller's requested model name in the response,
    # so LibreChat's agents-client doesn't reject the chunks on model mismatch.
    if _has_image(req.messages):
        return route("local-vision", req.messages, gpu_lane="VISION", timeout=300, stream=req.stream, respond_as=req.model)

    model_lower = req.model.lower()
    if "vision" in model_lower:
        return route("local-vision", req.messages, gpu_lane="VISION", timeout=300, stream=req.stream, respond_as=req.model)
    if "coder" in model_lower:
        return route("local-coder", req.messages, gpu_lane="LLM", stream=req.stream, respond_as=req.model)
    return route("local-llm", req.messages, gpu_lane="LLM", stream=req.stream, respond_as=req.model)


def _response_text(response) -> str:
    """Best-effort extraction of the assistant's content from a chat response."""
    try:
        return response["choices"][0]["message"]["content"] or ""
    except (KeyError, IndexError, TypeError):
        return ""


def _sse_error_frames(public_model: str, message: str) -> bytes:
    """A single well-formed chat.completion chunk + DONE terminator.

    Used when the upstream returns non-200 or the request raises: LibreChat
    parses each SSE frame and accesses delta.role, so a raw error body would
    crash its agents-client. This shape mimics a normal completion and
    displays the error text as the assistant's reply.
    """
    chunk = {
        "id": f"err-{int(time.time())}",
        "object": "chat.completion.chunk",
        "created": int(time.time()),
        "model": public_model,
        "choices": [{
            "index": 0,
            "delta": {"role": "assistant", "content": message},
            "finish_reason": "stop",
        }],
    }
    return (
        b"data: " + json.dumps(chunk).encode("utf-8") + b"\n\n"
        + b"data: [DONE]\n\n"
    )


def route(model: str, messages: list, gpu_lane: str = "LLM", timeout: int = 180, stream: bool = False, respond_as: str | None = None):
    headers = {"Content-Type": "application/json"}
    if LITELLM_MASTER_KEY:
        headers["Authorization"] = f"Bearer {LITELLM_MASTER_KEY}"

    # The name we present in the response. Defaults to the upstream model name
    # when not overridden, preserving prior behavior for non-LibreChat callers.
    public_model = respond_as or model

    if stream:
        def _generate():
            try:
                with gpu.acquire(gpu_lane):
                    with requests.post(
                        f"{LITELLM_BASE}/v1/chat/completions",
                        json={"model": model, "messages": messages, "stream": True},
                        headers=headers,
                        timeout=timeout,
                        stream=True,
                    ) as r:
                        if r.status_code != 200:
                            body = r.text[:400]
                            yield _sse_error_frames(
                                public_model,
                                f"Model error ({model}) {r.status_code}: {body}",
                            )
                            return
                        # Iterate line-by-line so we never tear an SSE frame across
                        # TCP chunks, and rewrite the model field per event.
                        for line in r.iter_lines(decode_unicode=False):
                            if not line:
                                continue
                            if line.startswith(b"data: "):
                                payload = line[6:]
                                if payload != b"[DONE]":
                                    try:
                                        obj = json.loads(payload)
                                        if isinstance(obj, dict) and "model" in obj:
                                            obj["model"] = public_model
                                        payload = json.dumps(obj).encode("utf-8")
                                    except Exception:
                                        pass
                                yield b"data: " + payload + b"\n\n"
                            else:
                                yield line + b"\n\n"
            except requests.exceptions.Timeout:
                yield _sse_error_frames(public_model, f"Model request timed out ({model}).")
            except Exception as e:
                yield _sse_error_frames(public_model, f"Routing failed ({model}): {e}")
        return StreamingResponse(_generate(), media_type="text/event-stream")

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

    data = r.json()
    if isinstance(data, dict) and "model" in data:
        data["model"] = public_model
    return data


def openai_response(content: str):
    return {
        "choices": [
            {"message": {"role": "assistant", "content": content}}
        ]
    }


# ----------------------------------------------------------------------
# Voice loop: STT -> LLM -> TTS in one HTTP call.
# Returns audio/wav. Transcript and reply text are base64-encoded into
# response headers so a Windows tray client can show them without a
# second round-trip.
# ----------------------------------------------------------------------

def _b64_header(text: str, max_len: int = 2000) -> str:
    """Encode `text` so it's safe in an HTTP header (ASCII-only)."""
    return base64.b64encode(text[:max_len].encode("utf-8")).decode("ascii")


def _select_litellm_model(model: str) -> tuple[str, str]:
    """Map an incoming model hint to (litellm_model, gpu_lane)."""
    m = model.lower()
    if "vision" in m:
        return "local-vision", "VISION"
    if "coder" in m:
        return "local-coder", "LLM"
    return "local-llm", "LLM"


@app.post("/v1/voice/turn")
async def voice_turn(
    audio: UploadFile = File(...),
    model: str = Form("local-llm"),
    voice: str = Form("af_bella"),
    language: str | None = Form(None),
):
    """Hear → think → speak loop.

    Multipart body: `audio` file (any format ffmpeg can decode).
    Form fields: `model`, `voice`, `language` (all optional).

    Returns audio/wav. Headers:
      X-Transcript-B64 — base64(utf-8) of the user's transcribed speech
      X-Reply-B64      — base64(utf-8) of the assistant's reply
    """
    # 1. STT: audio -> text
    blob = await audio.read()
    if not blob:
        raise HTTPException(400, "empty audio upload")

    try:
        r = requests.post(
            f"{STT_BASE}/v1/audio/transcriptions",
            files={"file": (audio.filename or "audio.wav", blob,
                            audio.content_type or "audio/wav")},
            data={"language": language} if language else {},
            timeout=120,
        )
    except Exception as e:
        raise HTTPException(502, f"STT unreachable: {e}")
    if r.status_code != 200:
        raise HTTPException(502, f"STT error {r.status_code}: {r.text[:200]}")

    user_text = (r.json().get("text") or "").strip()
    if not user_text:
        raise HTTPException(400, "no speech detected in audio")

    # 2. LLM: text -> reply (reuse the existing route helper)
    litellm_model, gpu_lane = _select_litellm_model(model)
    chat_resp = route(litellm_model,
                      [{"role": "user", "content": user_text}],
                      gpu_lane=gpu_lane)
    try:
        reply_text = chat_resp["choices"][0]["message"]["content"]
    except (KeyError, IndexError, TypeError):
        raise HTTPException(502, f"chat returned no choices: {chat_resp}")
    if not reply_text:
        raise HTTPException(502, "empty assistant reply")

    # 3. TTS: reply -> audio
    try:
        r = requests.post(
            f"{TTS_BASE}/v1/audio/speech",
            json={"input": reply_text, "voice": voice},
            timeout=60,
        )
    except Exception as e:
        raise HTTPException(502, f"TTS unreachable: {e}")
    if r.status_code != 200:
        raise HTTPException(502, f"TTS error {r.status_code}: {r.text[:200]}")

    return Response(
        content=r.content,
        media_type="audio/wav",
        headers={
            "X-Transcript-B64": _b64_header(user_text),
            "X-Reply-B64": _b64_header(reply_text),
        },
    )


# ----------------------------------------------------------------------
# Agent framework (Phase 4): pydantic-ai agents wired through LiteLLM.
# Agents register themselves in agents/__init__.py at import time.
# ----------------------------------------------------------------------


class AgentRunRequest(BaseModel):
    input: str


@app.get("/v1/agents")
def list_agents():
    """List all registered agent names."""
    return {"agents": sorted(AGENTS.keys())}


@app.post("/v1/agents/{name}/run")
async def run_agent(name: str, req: AgentRunRequest):
    """Run a registered agent against `req.input`. Returns the final output."""
    agent = AGENTS.get(name)
    if agent is None:
        raise HTTPException(404, f"agent not registered: {name!r}")

    t0 = time.perf_counter()
    try:
        result = await agent.run(req.input)
    except PermissionDenied as e:
        log_event("agent_permission_denied", agent=name, reason=str(e))
        raise HTTPException(403, f"permission denied: {e}")
    except Exception as e:
        log_event("agent_error", agent=name, error=str(e))
        raise HTTPException(502, f"agent run failed: {e}")
    latency_ms = int((time.perf_counter() - t0) * 1000)

    # pydantic-ai exposes the final string output as `.output` (newer)
    # or `.data` (older); accept either.
    output = getattr(result, "output", None) or getattr(result, "data", None) or str(result)
    output = str(output)

    record_turn(
        kind="agent",
        actor=name,
        input_text=req.input,
        output_text=output,
        latency_ms=latency_ms,
    )
    return {
        "agent": name,
        "input": req.input,
        "output": output,
    }


# ----------------------------------------------------------------------
# Episodic memory inspection (Phase 4, step 3b).
# Read-only. Useful for "what did Jarvis say yesterday" recall and for
# building a future memory-aware agent.
# ----------------------------------------------------------------------


@app.get("/v1/memory/turns")
def get_turns(kind: str | None = None, limit: int = 50):
    """Most recent turns, newest first. `kind` filters by 'chat'/'agent'/'voice'."""
    return {"turns": recent_turns(kind=kind, limit=min(max(limit, 1), 200))}


@app.get("/v1/memory/events")
def get_events(limit: int = 100):
    """Last N orchestrator-level events from the JSONL log."""
    return {"events": tail_events(limit=min(max(limit, 1), 500))}


# ----------------------------------------------------------------------
# Image generation (Phase 5, step 3): wrapper around tools.imagegen,
# which loads a curated workflow, submits to ComfyUI, polls for completion,
# and returns view URLs the client can fetch directly from ComfyUI.
# ----------------------------------------------------------------------

from tools.imagegen import generate_image as _generate_image, list_workflows


class ImageGenRequest(BaseModel):
    prompt: str
    workflow: str | None = None       # default: $DEFAULT_WORKFLOW (sd15_txt2img.json)
    seed: int | None = None           # default: random


@app.get("/v1/images/workflows")
def list_image_workflows():
    """Available workflows under $WORKFLOWS_DIR."""
    return {"workflows": list_workflows()}


@app.post("/v1/images/generations")
def image_generations(req: ImageGenRequest):
    """Generate an image via ComfyUI. Synchronous; returns when the run completes."""
    t0 = time.perf_counter()
    try:
        result = _generate_image(req.prompt, workflow=req.workflow, seed=req.seed)
    except FileNotFoundError as e:
        raise HTTPException(404, str(e))
    except TimeoutError as e:
        raise HTTPException(504, str(e))
    except Exception as e:
        raise HTTPException(502, f"image generation failed: {e}")
    latency_ms = int((time.perf_counter() - t0) * 1000)

    record_turn(
        kind="image",
        actor="user",
        model=result.get("workflow"),
        input_text=req.prompt,
        output_text=", ".join(result.get("view_urls", [])),
        latency_ms=latency_ms,
        meta={"seed": result.get("seed"), "files": result.get("files", [])},
    )
    return result


# ----------------------------------------------------------------------
# RAG (Phase 4, step 3): thin proxy in front of services/rag-worker.
# The orchestrator owns the public /v1/rag surface so clients (LibreChat,
# agents, eventual tray app) don't need a second hostname.
# ----------------------------------------------------------------------


class RagQueryRequest(BaseModel):
    query: str
    limit: int = 5


@app.post("/v1/rag/query")
def rag_query(req: RagQueryRequest):
    """Vector search against the rag-worker's qdrant collection."""
    try:
        r = requests.post(
            f"{RAG_BASE}/search",
            json={"query": req.query, "limit": req.limit},
            timeout=30,
        )
    except Exception as e:
        raise HTTPException(502, f"rag-worker unreachable: {e}")
    if r.status_code != 200:
        raise HTTPException(r.status_code, r.text[:500])
    return r.json()


@app.post("/v1/rag/ingest")
async def rag_ingest(file: UploadFile = File(...)):
    """Upload a document (pdf/txt/md/csv/json/html) for chunking + embedding."""
    blob = await file.read()
    if not blob:
        raise HTTPException(400, "empty upload")
    try:
        r = requests.post(
            f"{RAG_BASE}/ingest",
            files={"file": (
                file.filename or "upload.bin",
                blob,
                file.content_type or "application/octet-stream",
            )},
            timeout=180,
        )
    except Exception as e:
        raise HTTPException(502, f"rag-worker unreachable: {e}")
    if r.status_code != 200:
        raise HTTPException(r.status_code, r.text[:500])
    return r.json()


@app.get("/v1/rag/stats")
def rag_stats():
    """Pass-through to rag-worker /stats: collection size, status."""
    try:
        r = requests.get(f"{RAG_BASE}/stats", timeout=10)
    except Exception as e:
        raise HTTPException(502, f"rag-worker unreachable: {e}")
    if r.status_code != 200:
        raise HTTPException(r.status_code, r.text[:500])
    return r.json()


# ----------------------------------------------------------------------
# Detection (Phase 5, step 5): thin proxy in front of services/detect.
# Caller posts an image + task name; the detect service runs Florence-2
# and returns post-processed results (bboxes, labels, captions, OCR).
# ----------------------------------------------------------------------


@app.post("/v1/detect")
async def detect_image(
    image: UploadFile = File(...),
    task: str = Form("caption"),
    text_input: str = Form(""),
):
    """Run a Florence-2 task on `image` via ai-detect."""
    blob = await image.read()
    if not blob:
        raise HTTPException(400, "empty image upload")
    try:
        r = requests.post(
            f"{DETECT_BASE}/v1/detect",
            files={"image": (
                image.filename or "image.png",
                blob,
                image.content_type or "image/png",
            )},
            data={"task": task, "text_input": text_input},
            timeout=120,
        )
    except Exception as e:
        raise HTTPException(502, f"detect service unreachable: {e}")
    if r.status_code != 200:
        raise HTTPException(r.status_code, r.text[:500])
    return r.json()
