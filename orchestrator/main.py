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
  7. Async job system via NATS JetStream (Phase 6).
"""
import asyncio
import base64
import json
import os
import threading
import time
import uuid
from datetime import datetime

import requests
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import Response, StreamingResponse
from pydantic import BaseModel, PrivateAttr, model_validator

from agents import AGENTS
from generate_intent import classify_generate_intent
from gpu_controller import GPUTrafficController
from jobs import Job, JobBus, JobStatus, JobType
from model_routing import select_model_route
from memory import (
    init_qdrant,
    log_event,
    recent_turns,
    record_turn,
    run_fusion,
    tail_events,
    write_memory,
)
from permissions import PermissionDenied
from tools import generate_image
from video_requests import normalize_video_params
from video_files import VideoFileUnavailable, resolve_verified_video
from image_files import ImageFileUnavailable, open_image_output

LITELLM_BASE = os.getenv("LITELLM_BASE", "http://ai-litellm:4000")
LITELLM_MASTER_KEY = os.getenv("LITELLM_MASTER_KEY", "")
STT_BASE = os.getenv("STT_BASE", "http://ai-stt:8000")
TTS_BASE = os.getenv("TTS_BASE", "http://ai-tts:8000")
RAG_BASE = os.getenv("RAG_BASE", "http://rag-worker:9001")
DETECT_BASE = os.getenv("DETECT_BASE", "http://ai-detect:8000")
GRAPH_MEMORY_BASE = os.getenv("GRAPH_MEMORY_BASE", "http://ai-graph-memory:9002")
CIE_BASE = os.getenv("CIE_BASE", "http://ai-causal-engine:9003")
VERIFIED_VIDEO_DIR = os.getenv("VERIFIED_VIDEO_DIR", "/verified-video")
VIDEO_DOWNLOAD_BASE_URL = os.getenv(
    "VIDEO_DOWNLOAD_BASE_URL", "http://127.0.0.1:8001"
)
COMFY_IMAGE_OUTPUT_DIR = os.getenv("COMFY_IMAGE_OUTPUT_DIR", "/comfy-images")

gpu = GPUTrafficController()
bus = JobBus()
app = FastAPI()


class ChatRequest(BaseModel):
    model: str
    messages: list
    stream: bool = False

    # OpenAI-compatible tool calling.
    # LibreChat sends MCP tool definitions through these fields.
    tools: list | None = None
    tool_choice: object | None = None
    parallel_tool_calls: bool | None = None


class GenerateRequest(BaseModel):
    type: str | None = None  # "chat", "image", or "video"
    model: str | None = None  # for chat
    messages: list | None = None  # for chat
    prompt: str | None = None  # for image/video, or inferred chat
    workflow: str | None = None  # for image (default: sd15_txt2img.json)
    preset: str | None = None  # for video (default: fast)
    seed: int | None = None  # for image/video

    _raw_video_params: dict[str, object] | None = PrivateAttr(default=None)
    _is_video_request: bool = PrivateAttr(default=False)

    @model_validator(mode="wrap")
    @classmethod
    def preserve_raw_video_params(cls, data, handler):
        """Bypass field coercion only for requests routed to video."""
        if not isinstance(data, dict):
            return handler(data)

        request_type = data.get("type")
        prompt = data.get("prompt")
        is_video = request_type == "video"

        if request_type is None and isinstance(prompt, str):
            is_video = classify_generate_intent(prompt) == "video"

        if not is_video:
            return handler(data)

        sanitized = {
            "type": request_type,
            "prompt": prompt if isinstance(prompt, str) else None,
        }

        request = handler(sanitized)
        request._raw_video_params = {
            key: value for key, value in data.items() if key != "type"
        }
        request._is_video_request = True
        return request


class JobsRequest(BaseModel):
    type: str  # "image" or "video"
    params: dict  # {prompt, workflow, seed, ...}


class GPULeaseRequest(BaseModel):
    lane: str
    holder: str
    ttl: int


class GPUHeartbeatRequest(BaseModel):
    lease_id: str


class GPUReleaseRequest(BaseModel):
    lease_id: str
    fencing_token: int


@app.on_event("startup")
async def startup_event():
    init_qdrant()
    log_event("orchestrator_started")

    # Initialize NATS job system (async, in the FastAPI event loop).
    try:
        await bus.connect()
        log_event("nats_connected")
    except Exception as e:
        log_event("nats_init_failed", error=str(e))


@app.on_event("shutdown")
def shutdown_event():
    log_event("orchestrator_stopped")


@app.get("/healthz")
def healthz():
    return {"status": "ok"}


@app.get("/v1/models")
def list_models():
    """OpenAI-compatible models endpoint for model discovery."""
    return {
        "object": "list",
        "data": [
            {
                "id": "local-hermes",
                "object": "model",
                "created": 1700000000,
                "owned_by": "litellm",
            },
            {
                "id": "local-hermes-ollama",
                "object": "model",
                "created": 1700000000,
                "owned_by": "litellm",
            },
            {
                "id": "local-llm",
                "object": "model",
                "created": 1700000000,
                "owned_by": "litellm",
            },
            {
                "id": "local-vision",
                "object": "model",
                "created": 1700000000,
                "owned_by": "litellm",
            },
            {
                "id": "local-hermes-pro",
                "object": "model",
                "created": 1700000000,
                "owned_by": "litellm",
            },
            {
                "id": "local-coder",
                "object": "model",
                "created": 1700000000,
                "owned_by": "litellm",
            },
            {
                "id": "local-reasoner",
                "object": "model",
                "created": 1700000000,
                "owned_by": "litellm",
            },
            {
                "id": "local-agent",
                "object": "model",
                "created": 1700000000,
                "owned_by": "litellm",
            },
            {
                "id": "local-vision-heavy",
                "object": "model",
                "created": 1700000000,
                "owned_by": "litellm",
            },
        ],
    }


@app.get("/internal/debug/bus-status")
def bus_status():
    """Debug endpoint: check if bus is initialized."""
    return {
        "bus_nc_connected": bus.nc is not None,
        "bus_js_ready": bus.js is not None,
        "bus_kv_ready": bus.kv is not None,
    }


def _extract_user_message(messages: list) -> str:
    """Extract text from the last OpenAI-format chat message."""
    if not messages or not isinstance(messages[-1], dict):
        return ""

    content = messages[-1].get("content", "") or ""

    if isinstance(content, list):
        return " ".join(
            part.get("text", "")
            for part in content
            if isinstance(part, dict) and part.get("type") == "text"
        )

    return content


@app.post("/v1/chat/completions")
async def chat(req: ChatRequest):
    user_message = _extract_user_message(req.messages)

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

    # Any attached image forces the vision lane, even if the user picked a
    # text-only model.
    #
    # respond_as preserves the caller's requested model name in the response,
    # so LibreChat's agent client does not reject chunks on model mismatch.
    if _has_image(req.messages):
        return route(
            "local-vision",
            req.messages,
            gpu_lane="VISION",
            timeout=300,
            stream=req.stream,
            respond_as=req.model,
            tools=req.tools,
            tool_choice=req.tool_choice,
            parallel_tool_calls=req.parallel_tool_calls,
        )

    # Existing image-generation shortcut.
    if "generate image" in user_message.lower():
        if ":" in user_message:
            actual_prompt = user_message.split(":", 1)[1].strip()
        else:
            actual_prompt = user_message

        try:
            with gpu.acquire("IMAGEGEN"):
                result = generate_image(actual_prompt)

            n = len(result["files"])
            urls = ", ".join(result["view_urls"])

            return openai_response(
                f"Generated {n} image(s) via {result['workflow']} "
                f"(seed {result['seed']}): {urls}"
            )

        except Exception as e:
            return openai_response(f"Image generation failed: {e}")

    model, gpu_lane = select_model_route(req.model)

    timeout = 180

    if model in {"local-vision", "local-agent"}:
        timeout = 300
    elif model in {
        "local-vision-heavy",
        "local-coder",
        "local-reasoner",
    }:
        timeout = 600

    return route(
        model,
        req.messages,
        gpu_lane=gpu_lane,
        timeout=timeout,
        stream=req.stream,
        respond_as=req.model,
        tools=req.tools,
        tool_choice=req.tool_choice,
        parallel_tool_calls=req.parallel_tool_calls,
    )


def _response_text(response) -> str:
    """Best-effort extraction of assistant text from a non-streaming response."""
    try:
        return response["choices"][0]["message"]["content"] or ""
    except (KeyError, IndexError, TypeError):
        return ""


def _sse_error_frames(public_model: str, message: str) -> bytes:
    """Return one valid OpenAI-style error chunk followed by [DONE].

    LibreChat expects valid chat.completion.chunk SSE frames even when the
    upstream model fails. Returning arbitrary JSON/text here can break the
    agent client.
    """
    chunk = {
        "id": f"err-{int(time.time())}",
        "object": "chat.completion.chunk",
        "created": int(time.time()),
        "model": public_model,
        "choices": [
            {
                "index": 0,
                "delta": {
                    "role": "assistant",
                    "content": message,
                },
                "finish_reason": "stop",
            }
        ],
    }

    return (
        b"data: "
        + json.dumps(chunk).encode("utf-8")
        + b"\n\n"
        + b"data: [DONE]\n\n"
    )


def route(
    model: str,
    messages: list,
    gpu_lane: str = "CPU",
    timeout: int = 180,
    stream: bool = False,
    respond_as: str | None = None,
    tools: list | None = None,
    tool_choice=None,
    parallel_tool_calls: bool | None = None,
):
    """Forward an OpenAI-compatible chat request through LiteLLM.

    Tool-related fields from LibreChat/MCP are preserved so vLLM can perform
    native tool selection and emit OpenAI-compatible `tool_calls`.
    """
    headers = {
        "Content-Type": "application/json",
    }

    if LITELLM_MASTER_KEY:
        headers["Authorization"] = f"Bearer {LITELLM_MASTER_KEY}"

    # Model name exposed back to LibreChat. The physical LiteLLM model may be
    # different from the logical model requested by the client.
    public_model = respond_as or model

    # Build the upstream request exactly once.
    request_payload = {
        "model": model,
        "messages": messages,
        "stream": stream,
    }

    # Preserve LibreChat/MCP tool definitions.
    if tools:
        request_payload["tools"] = tools

    if tool_choice is not None:
        request_payload["tool_choice"] = tool_choice

    if parallel_tool_calls is not None:
        request_payload["parallel_tool_calls"] = parallel_tool_calls

    if stream:

        def _generate():
            try:
                with gpu.acquire(gpu_lane):
                    with requests.post(
                        f"{LITELLM_BASE}/v1/chat/completions",
                        json=request_payload,
                        headers=headers,
                        timeout=timeout,
                        stream=True,
                    ) as r:

                        if r.status_code != 200:
                            body = r.text[:400]

                            yield _sse_error_frames(
                                public_model,
                                f"Model error ({model}) "
                                f"{r.status_code}: {body}",
                            )
                            return

                        # Read complete SSE lines so a JSON frame is never
                        # accidentally split across TCP chunks.
                        for line in r.iter_lines(decode_unicode=False):
                            if not line:
                                continue

                            if line.startswith(b"data: "):
                                event_payload = line[6:]

                                if event_payload != b"[DONE]":
                                    try:
                                        obj = json.loads(event_payload)

                                        if (
                                            isinstance(obj, dict)
                                            and "model" in obj
                                        ):
                                            obj["model"] = public_model

                                        event_payload = json.dumps(
                                            obj
                                        ).encode("utf-8")

                                    except Exception:
                                        # If a frame cannot be decoded, pass it
                                        # through unchanged rather than killing
                                        # the entire stream.
                                        pass

                                yield (
                                    b"data: "
                                    + event_payload
                                    + b"\n\n"
                                )

                            else:
                                yield line + b"\n\n"

            except requests.exceptions.Timeout:
                yield _sse_error_frames(
                    public_model,
                    f"Model request timed out ({model}).",
                )

            except Exception as e:
                yield _sse_error_frames(
                    public_model,
                    f"Routing failed ({model}): {e}",
                )

        return StreamingResponse(
            _generate(),
            media_type="text/event-stream",
        )

    # Non-streaming path.
    try:
        with gpu.acquire(gpu_lane):
            r = requests.post(
                f"{LITELLM_BASE}/v1/chat/completions",
                json=request_payload,
                headers=headers,
                timeout=timeout,
            )

    except requests.exceptions.Timeout:
        return openai_response(
            f"Model request timed out ({model})."
        )

    except Exception as e:
        return openai_response(
            f"Routing failed ({model}): {e}"
        )

    if r.status_code != 200:
        return openai_response(
            f"Model error ({model}): "
            f"{r.status_code} {r.text[:500]}"
        )

    data = r.json()

    if isinstance(data, dict) and "model" in data:
        data["model"] = public_model

    return data


def openai_response(content: str):
    return {
        "choices": [
            {
                "message": {
                    "role": "assistant",
                    "content": content,
                }
            }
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
    litellm_model, gpu_lane = select_model_route(model)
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

    # Agents built via make_agent() carry their configured model on
    # agent.model.model_name. Route through the same lane mapping the
    # chat-completions path uses so a GPU-backed agent model (e.g.
    # local-hermes) evicts/starts the right vLLM service before running,
    # instead of silently falling back to whatever's already active. This
    # was previously missing here (unlike _chat_dispatch's route()), so
    # any agent on a GPU lane would either hit a stopped service or, if
    # its model_name happened to fall through to "local-llm", would run
    # on Ollama's CPU-only lane regardless of what it was configured for.
    _, gpu_lane = select_model_route(getattr(agent.model, "model_name", ""))

    t0 = time.perf_counter()
    try:
        with gpu.acquire(gpu_lane):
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
        with gpu.acquire("IMAGEGEN"):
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
# Fusion memory (Phase 7): the orchestrator is the decision layer, so it
# owns the public /v1/memory surface. Reads fuse vector recall (rag-worker)
# with graph expansion (graph-memory) + recency decay; writes dual-write to
# both stores. See orchestrator/memory/fusion.py.
# ----------------------------------------------------------------------


class MemoryIngestRequest(BaseModel):
    text: str
    metadata: dict = {}


class MemoryRetrieveRequest(BaseModel):
    query: str
    limit: int = 10
    hops: int = 1


@app.post("/v1/memory/ingest")
def memory_ingest(req: MemoryIngestRequest):
    """Dual-write a memory: embed snippet (vector) + extract graph (graph)."""
    result = write_memory(req.text, req.metadata)
    if not result.get("ok"):
        log_event("memory_ingest_partial", detail=result)
    return result


@app.post("/v1/memory/retrieve")
def memory_retrieve(req: MemoryRetrieveRequest):
    """Fused recall: vector + graph + recency, merged and reranked."""
    return run_fusion(req.query, limit=req.limit, hops=req.hops)


@app.get("/v1/memory/graph/neighbors/{node_id}")
def memory_graph_neighbors(node_id: str):
    """Pass-through to graph-memory: one-hop dependency view for a node."""
    try:
        r = requests.get(f"{GRAPH_MEMORY_BASE}/neighbors/{node_id}", timeout=15)
    except Exception as e:
        raise HTTPException(502, f"graph-memory unreachable: {e}")
    if r.status_code != 200:
        raise HTTPException(r.status_code, r.text[:500])
    return r.json()


@app.get("/v1/memory/graph/stats")
def memory_graph_stats():
    """Graph size (node/edge counts) from graph-memory."""
    try:
        r = requests.get(f"{GRAPH_MEMORY_BASE}/stats", timeout=10)
    except Exception as e:
        raise HTTPException(502, f"graph-memory unreachable: {e}")
    if r.status_code != 200:
        raise HTTPException(r.status_code, r.text[:500])
    return r.json()


class JobMemoryRequest(BaseModel):
    job_id: str
    type: str
    status: str
    prompt: str = ""
    summary: str = ""
    model: str | None = None
    meta: dict = {}


def _cie_event(event_type: str, component: str, payload: dict, severity: str = "low") -> None:
    """Fire-and-forget: send a typed event to the Causal Incident Engine."""
    try:
        requests.post(
            f"{CIE_BASE}/event",
            json={
                "type": event_type,
                "source": "orchestrator",
                "component": component,
                "severity": severity,
                "payload": payload,
            },
            timeout=5,
        )
    except Exception:
        pass  # CIE is enhancement-only; never block the caller


@app.post("/internal/memory/job")
def internal_memory_job(req: JobMemoryRequest):
    """Memory writeback hook called by the job worker after a job finishes.

    Records the job as an episodic turn and dual-writes a compact summary
    into fusion memory so future jobs/agents can recall prior work. Also
    forwards a typed event to the CIE so job outcomes become incidents.
    Internal only (not exposed publicly); best-effort, never blocks the worker.
    """
    record_turn(
        kind="job",
        actor="job-worker",
        model=req.model,
        input_text=req.prompt,
        output_text=req.summary,
        meta={"job_id": req.job_id, "type": req.type, "status": req.status, **req.meta},
    )

    # Forward to the Causal Incident Engine in a background thread.
    cie_type = f"job.{req.status}"
    cie_severity = "medium" if req.status == "error" else "low"
    threading.Thread(
        target=_cie_event,
        args=(cie_type, f"ai-job-worker:{req.type}", {
            "job_id": req.job_id,
            "type": req.type,
            "status": req.status,
            "prompt": req.prompt,
            "summary": req.summary,
            **req.meta,
        }, cie_severity),
        daemon=True,
    ).start()

    # Only commit successful work to long-term fusion memory; failed jobs
    # stay in episodic/event logs but don't pollute the knowledge graph.
    if req.status != "done":
        return {"ok": True, "stored": False, "reason": f"status={req.status}"}

    text = f"Job {req.type} ({req.job_id}): {req.prompt}\nResult: {req.summary}".strip()
    result = write_memory(
        text,
        metadata={
            "type": "job",
            "source_name": f"job:{req.type}",
            "job_id": req.job_id,
        },
    )
    return {"ok": result.get("ok", False), "stored": True, "detail": result}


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


# ----------------------------------------------------------------------
# Job system (Phase 6): unified /v1/generate dispatcher + async jobs via NATS.
# Async image/video → enqueued to NATS JetStream, returns {job_id, status}.
# Chat requests → served inline (synchronous).
# ----------------------------------------------------------------------


@app.post("/v1/generate")
async def unified_generate(req: GenerateRequest):
    """Unified entry point for generation requests.

    Body: { type: "chat|image|video", ... }. If type is omitted, a bare
    prompt is classified locally without starting a model.
    - chat: model, messages (synchronous, returns completion inline)
    - image: prompt, workflow, seed (async, returns job_id and status)
    - video: prompt, preset, seed (async, returns job_id and status)
    """
    inferred_type = req.type is None
    req_type = req.type
    if req._is_video_request:
        req_type = "video"
    elif inferred_type:
        if not req.prompt:
            raise HTTPException(400, "type is required unless prompt is set")
        req_type = classify_generate_intent(req.prompt)

    if req_type == "chat":
        # Synchronous chat path — use existing router.
        model = req.model
        messages = req.messages
        if inferred_type and (not model or not messages):
            if not req.prompt:
                raise HTTPException(
                    400,
                    "chat requires model and messages, or a bare prompt",
                )
            model = model or "local-llm"
            messages = messages or [{"role": "user", "content": req.prompt}]
        elif not model or not messages:
            raise HTTPException(400, "chat requires model and messages")
        chat_req = ChatRequest(model=model, messages=messages, stream=False)
        return await _chat_dispatch(
            chat_req,
            _extract_user_message(messages),
        )

    elif req_type == "image":
        # Async image job.
        if not req.prompt:
            raise HTTPException(400, "image requires prompt")
        job = Job(
            id=str(uuid.uuid4()),
            type=JobType.IMAGE,
            status=JobStatus.QUEUED,
            params={
                "prompt": req.prompt,
                "workflow": req.workflow or "sd15_txt2img.json",
                "seed": req.seed,
            },
            created_at=datetime.utcnow(),
            updated_at=datetime.utcnow(),
        )
        try:
            await bus.submit(job)
            return {
                "job_id": job.id,
                "status": "queued",
                "type": "image",
            }
        except Exception as e:
            log_event(
                "job_submit_failed",
                job_id=job.id,
                error_type=type(e).__name__,
            )
            raise HTTPException(502, "job submission failed") from None

    elif req_type == "video":
        # Async video job.
        try:
            params = normalize_video_params(req._raw_video_params or {})
        except ValueError as e:
            raise HTTPException(400, str(e))
        job = Job(
            id=str(uuid.uuid4()),
            type=JobType.VIDEO,
            status=JobStatus.QUEUED,
            params=params,
            created_at=datetime.utcnow(),
            updated_at=datetime.utcnow(),
        )
        try:
            await bus.submit(job)
            return {
                "job_id": job.id,
                "status": "queued",
                "type": "video",
            }
        except Exception as e:
            log_event(
                "job_submit_failed",
                job_id=job.id,
                error_type=type(e).__name__,
            )
            raise HTTPException(502, "job submission failed") from None

    else:
        raise HTTPException(400, f"unknown request type: {req_type}")


@app.post("/v1/jobs")
async def enqueue_job(req: JobsRequest):
    """Lower-level job enqueue. Same as POST /v1/generate for image/video."""
    if req.type not in ["image", "video"]:
        raise HTTPException(400, f"unknown job type: {req.type}")

    params = req.params
    if req.type == "video":
        try:
            params = normalize_video_params(params)
        except ValueError as e:
            raise HTTPException(400, str(e))

    job = Job(
        id=str(uuid.uuid4()),
        type=JobType(req.type),
        status=JobStatus.QUEUED,
        params=params,
        created_at=datetime.utcnow(),
        updated_at=datetime.utcnow(),
    )
    try:
        await bus.submit(job)
        return {
            "job_id": job.id,
            "status": "queued",
            "type": req.type,
        }
    except Exception as e:
        log_event(
            "job_submit_failed",
            job_id=job.id,
            error_type=type(e).__name__,
        )
        raise HTTPException(502, "job submission failed") from None


@app.get("/v1/jobs/{job_id}")
async def get_job_status(job_id: str):
    """Fetch job status by ID. Returns the job record or 404."""
    try:
        job = await bus.get(job_id)
    except Exception as e:
        log_event("job_get_failed", job_id=job_id, error_type=type(e).__name__)
        raise HTTPException(502, "failed to fetch job") from None

    if job is None:
        raise HTTPException(404, f"job not found: {job_id}")

    return _job_response(job)


@app.post("/v1/jobs/{job_id}/cancel")
async def cancel_job(job_id: str):
    """Cancel a queued job or request cancellation of a running job."""
    try:
        job = await bus.cancel(job_id)
    except Exception as e:
        log_event("job_cancel_failed", job_id=job_id, error_type=type(e).__name__)
        raise HTTPException(502, "failed to cancel job") from None

    if job is None:
        raise HTTPException(404, f"job not found: {job_id}")

    return _job_response(job)


@app.get("/v1/jobs/{job_id}/video")
async def download_job_video(job_id: str):
    """Serve only a canonical final whose stored job proves verification."""
    try:
        job = await bus.get(job_id)
    except Exception as e:
        log_event(
            "job_video_get_failed",
            job_id=job_id,
            error_type=type(e).__name__,
        )
        raise HTTPException(502, "failed to fetch video") from None

    try:
        opened = resolve_verified_video(
            job_id,
            job,
            VERIFIED_VIDEO_DIR,
            download_base_url=VIDEO_DOWNLOAD_BASE_URL,
        )
    except VideoFileUnavailable:
        raise HTTPException(404, "video not found") from None
    return _stream_opened_media(opened)


def _stream_opened_media(opened):
    def body():
        try:
            while chunk := opened.file.read(1024 * 1024):
                yield chunk
        finally:
            opened.close()
    return StreamingResponse(
        body(),
        media_type=opened.media_type,
        headers={"Content-Disposition": f'inline; filename="{opened.filename}"'},
    )


@app.get("/v1/images/view")
async def view_generated_image(filename: str, subfolder: str = "", type: str = "output"):
    try:
        opened = open_image_output(COMFY_IMAGE_OUTPUT_DIR, filename, subfolder, type)
    except ImageFileUnavailable:
        raise HTTPException(404, "image not found") from None
    return _stream_opened_media(opened)


def _job_response(job: Job) -> dict:
    """Serialize the public job status contract."""
    return {
        "job_id": job.id,
        "type": job.type,
        "status": job.status,
        "params": job.params,
        "result": job.result,
        "error": job.error,
        "created_at": job.created_at.isoformat(),
        "updated_at": job.updated_at.isoformat(),
    }


# ----------------------------------------------------------------------
# Internal GPU lease API (for remote workers via NATS).
# Exposes the gpu_controller's lease state machine.
# NOT public; used only by orchestrator workers.
# ----------------------------------------------------------------------


@app.post("/internal/gpu/acquire")
def acquire_gpu_lease(req: GPULeaseRequest):
    """Acquire a GPU lane lease for a remote worker.

    Returns: { lease_id, fencing_token }
    Worker must heartbeat periodically or the lease will expire.
    """
    try:
        grant = gpu.lease_acquire(req.lane, req.holder, req.ttl)
        return grant
    except ValueError as e:
        raise HTTPException(400, str(e))
    except Exception as e:
        log_event("gpu_acquire_failed", error=str(e))
        raise HTTPException(502, f"GPU lease acquisition failed: {e}")


@app.post("/internal/gpu/heartbeat")
def heartbeat_gpu_lease(req: GPUHeartbeatRequest):
    """Refresh a GPU lease heartbeat.

    Returns: { valid: true/false }
    Worker should call this periodically to keep the lease alive.
    """
    valid = gpu.lease_heartbeat(req.lease_id)
    return {"valid": valid}


@app.post("/internal/gpu/lease-status")
def status_gpu_lease(req: GPUHeartbeatRequest):
    """Read lease validity without refreshing its heartbeat or TTL."""
    return {"valid": gpu.lease_is_valid(req.lease_id)}


@app.post("/internal/gpu/release")
def release_gpu_lease(req: GPUReleaseRequest):
    """Release a GPU lease (with fencing token for safety).

    Returns: { released: true/false }
    Worker calls this when done executing.
    Fencing prevents zombie workers from releasing leases they don't own.
    """
    released = gpu.lease_release(req.lease_id, req.fencing_token)
    return {"released": released}
