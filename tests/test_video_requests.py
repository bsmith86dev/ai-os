"""Contracts for video request normalization and cancellation."""

import asyncio
import json
import sys
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
from fastapi.testclient import TestClient
from nats.js.errors import KeyNotFoundError, KeyWrongLastSequenceError


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
ORCHESTRATOR_ROOT = REPOSITORY_ROOT / "orchestrator"
sys.path.insert(0, str(REPOSITORY_ROOT))
sys.path.insert(0, str(ORCHESTRATOR_ROOT))


from jobs import Job, JobBus
from tests.hermetic_orchestrator import load_hermetic_orchestrator_main
from video_requests import MAX_SEED, normalize_video_params


main = load_hermetic_orchestrator_main()
client = TestClient(main.app, raise_server_exceptions=False)


def test_video_defaults_to_fast_with_a_bounded_generated_seed():
    normalized = normalize_video_params({"prompt": "a lighthouse in a storm"})

    assert normalized["prompt"] == "a lighthouse in a storm"
    assert normalized["preset"] == "fast"
    assert type(normalized["seed"]) is int
    assert 0 <= normalized["seed"] <= MAX_SEED
    assert set(normalized) == {"prompt", "preset", "seed"}


def test_quality_is_accepted_without_changing_the_prompt():
    prompt = "  fog rolling through a pine forest  "

    normalized = normalize_video_params({"prompt": prompt, "preset": "quality"})

    assert normalized["prompt"] == prompt
    assert normalized["preset"] == "quality"


@pytest.mark.parametrize("prompt", [None, "", "   "])
def test_blank_prompt_is_rejected(prompt):
    with pytest.raises(ValueError, match="^video prompt must be a non-empty string$"):
        normalize_video_params({"prompt": prompt})


def test_unknown_preset_is_rejected():
    with pytest.raises(
        ValueError,
        match="^video preset must be one of: fast, quality$",
    ):
        normalize_video_params({"prompt": "waves", "preset": "cinematic"})


@pytest.mark.parametrize("seed", [None, True, -1, MAX_SEED + 1])
def test_invalid_seed_is_rejected(seed):
    with pytest.raises(
        ValueError,
        match=f"^video seed must be an integer between 0 and {MAX_SEED}$",
    ):
        normalize_video_params({"prompt": "waves", "seed": seed})


@pytest.mark.parametrize("key", ["extra", "workflow"])
def test_unknown_or_caller_supplied_workflow_is_rejected(key):
    with pytest.raises(ValueError, match=f"^unsupported video parameter: {key}$"):
        normalize_video_params({"prompt": "waves", key: "value"})


def test_repeated_normalization_preserves_a_supplied_seed():
    first = normalize_video_params({"prompt": "waves", "seed": 1234})
    second = normalize_video_params(first)

    assert first == second


def test_normalization_does_not_mutate_image_parameters():
    image_params = {
        "prompt": "a still image",
        "workflow": "sd15_txt2img.json",
        "seed": 9,
    }
    original = image_params.copy()

    with pytest.raises(ValueError, match="^unsupported video parameter: workflow$"):
        normalize_video_params(image_params)

    assert image_params == original


class CapturingBus:
    def __init__(self):
        self.jobs = []

    async def submit(self, job):
        self.jobs.append(job)
        return job.id


def test_generate_and_jobs_store_the_same_normalized_video_params(monkeypatch):
    capturing_bus = CapturingBus()
    monkeypatch.setattr(main, "bus", capturing_bus)
    payload = {
        "prompt": "a paper airplane sailing over a city",
        "preset": "quality",
        "seed": 1776,
    }

    generated = client.post("/v1/generate", json={"type": "video", **payload})
    enqueued = client.post("/v1/jobs", json={"type": "video", "params": payload})

    assert generated.status_code == 200
    assert enqueued.status_code == 200
    assert [job.params for job in capturing_bus.jobs] == [payload, payload]


@pytest.mark.parametrize(
    ("method", "path", "payload", "operation", "detail", "event"),
    [
        (
            "post",
            "/v1/generate",
            {"type": "video", "prompt": "waves"},
            "submit",
            "job submission failed",
            "job_submit_failed",
        ),
        (
            "post",
            "/v1/generate",
            {"type": "image", "prompt": "a still life"},
            "submit",
            "job submission failed",
            "job_submit_failed",
        ),
        (
            "post",
            "/v1/jobs",
            {"type": "video", "params": {"prompt": "waves"}},
            "submit",
            "job submission failed",
            "job_submit_failed",
        ),
        (
            "get",
            "/v1/jobs/video-job",
            None,
            "get",
            "failed to fetch job",
            "job_get_failed",
        ),
        (
            "post",
            "/v1/jobs/video-job/cancel",
            None,
            "cancel",
            "failed to cancel job",
            "job_cancel_failed",
        ),
    ],
)
def test_job_api_failures_never_expose_exception_details(
    monkeypatch,
    method,
    path,
    payload,
    operation,
    detail,
    event,
):
    sentinel = "/run/secrets/private.pem https://user:pass@example.invalid"
    failing_call = AsyncMock(side_effect=RuntimeError(sentinel))
    events = []
    monkeypatch.setattr(main, "bus", SimpleNamespace(**{operation: failing_call}))
    monkeypatch.setattr(
        main,
        "log_event",
        lambda event_name, **fields: events.append((event_name, fields)),
    )

    response = client.request(method, path, json=payload)

    assert response.status_code == 502
    assert response.json() == {"detail": detail}
    captured = json.dumps(events)
    assert sentinel not in response.text
    assert sentinel not in captured
    assert "/run/secrets" not in captured
    assert "user:pass" not in captured
    assert events[0][0] == event
    assert events[0][1]["error_type"] == "RuntimeError"
    assert "error" not in events[0][1]


@pytest.mark.parametrize(
    ("path", "payload"),
    [
        (
            "/v1/generate",
            {"type": "video", "prompt": "waves", "preset": "unknown"},
        ),
        (
            "/v1/jobs",
            {
                "type": "video",
                "params": {"prompt": "waves", "preset": "unknown"},
            },
        ),
    ],
)
def test_unknown_video_preset_returns_400_before_publishing(
    monkeypatch,
    path,
    payload,
):
    submit = AsyncMock()
    monkeypatch.setattr(main, "bus", SimpleNamespace(submit=submit))

    response = client.post(path, json=payload)

    assert response.status_code == 400
    assert response.json()["detail"] == "video preset must be one of: fast, quality"
    submit.assert_not_awaited()


@pytest.mark.parametrize("parameter", ["width", "workflow"])
def test_both_video_entry_points_reject_forbidden_parameters_consistently(
    monkeypatch,
    parameter,
):
    capturing_bus = CapturingBus()
    monkeypatch.setattr(main, "bus", capturing_bus)
    value = 1024 if parameter == "width" else "caller.json"

    generated = client.post(
        "/v1/generate",
        json={"type": "video", "prompt": "waves", parameter: value},
    )
    enqueued = client.post(
        "/v1/jobs",
        json={
            "type": "video",
            "params": {"prompt": "waves", parameter: value},
        },
    )

    for response in (generated, enqueued):
        assert response.status_code == 400
        assert response.json()["detail"] == (
            f"unsupported video parameter: {parameter}"
        )
    assert capturing_bus.jobs == []


@pytest.mark.parametrize("seed", [True, "7"])
def test_both_video_entry_points_reject_non_integer_seed_consistently(
    monkeypatch,
    seed,
):
    capturing_bus = CapturingBus()
    monkeypatch.setattr(main, "bus", capturing_bus)

    generated = client.post(
        "/v1/generate",
        json={"type": "video", "prompt": "waves", "seed": seed},
    )
    enqueued = client.post(
        "/v1/jobs",
        json={
            "type": "video",
            "params": {"prompt": "waves", "seed": seed},
        },
    )

    for response in (generated, enqueued):
        assert response.status_code == 400
        assert response.json()["detail"] == (
            f"video seed must be an integer between 0 and {MAX_SEED}"
        )
    assert capturing_bus.jobs == []


@pytest.mark.parametrize(("seed", "expected"), [("7", 7), (19, 19)])
def test_image_seed_coercion_remains_compatible_without_video_normalization(
    monkeypatch,
    seed,
    expected,
):
    capturing_bus = CapturingBus()
    normalize = Mock(side_effect=AssertionError("video normalizer called"))
    monkeypatch.setattr(main, "bus", capturing_bus)
    monkeypatch.setattr(main, "normalize_video_params", normalize)

    response = client.post(
        "/v1/generate",
        json={"type": "image", "prompt": "a still life", "seed": seed},
    )

    assert response.status_code == 200
    assert capturing_bus.jobs[0].params["seed"] == expected
    normalize.assert_not_called()


def test_invalid_image_seed_retains_validation_response(monkeypatch):
    capturing_bus = CapturingBus()
    monkeypatch.setattr(main, "bus", capturing_bus)

    response = client.post(
        "/v1/generate",
        json={"type": "image", "prompt": "a still life", "seed": "invalid"},
    )

    assert response.status_code == 422
    assert response.json()["detail"][0]["loc"] == ["body", "seed"]
    assert capturing_bus.jobs == []


@pytest.mark.parametrize(
    ("extra", "detail"),
    [
        ({"width": 1024}, "unsupported video parameter: width"),
        (
            {"seed": "7"},
            f"video seed must be an integer between 0 and {MAX_SEED}",
        ),
    ],
)
def test_inferred_video_preserves_raw_parameters_for_validation(
    monkeypatch,
    extra,
    detail,
):
    capturing_bus = CapturingBus()
    monkeypatch.setattr(main, "bus", capturing_bus)

    response = client.post(
        "/v1/generate",
        json={"prompt": "make a video of ocean waves", **extra},
    )

    assert response.status_code == 400
    assert response.json()["detail"] == detail
    assert capturing_bus.jobs == []


def post_video_to_both_entry_points(field, value):
    generated = client.post(
        "/v1/generate",
        json={"type": "video", "prompt": "waves", field: value},
    )
    enqueued = client.post(
        "/v1/jobs",
        json={
            "type": "video",
            "params": {"prompt": "waves", field: value},
        },
    )
    return generated, enqueued


@pytest.mark.parametrize(
    ("field", "detail"),
    [
        ("preset", "video preset must be one of: fast, quality"),
        (
            "seed",
            f"video seed must be an integer between 0 and {MAX_SEED}",
        ),
        ("workflow", "unsupported video parameter: workflow"),
    ],
)
def test_explicit_null_video_fields_are_rejected_consistently(
    monkeypatch,
    field,
    detail,
):
    capturing_bus = CapturingBus()
    monkeypatch.setattr(main, "bus", capturing_bus)

    responses = post_video_to_both_entry_points(field, None)

    for response in responses:
        assert response.status_code == 400
        assert response.json()["detail"] == detail
    assert capturing_bus.jobs == []


@pytest.mark.parametrize(
    ("field", "value", "detail"),
    [
        ("prompt", 7, "video prompt must be a non-empty string"),
        ("preset", 7, "video preset must be one of: fast, quality"),
    ],
)
def test_non_string_video_prompt_and_preset_are_rejected_consistently(
    monkeypatch,
    field,
    value,
    detail,
):
    capturing_bus = CapturingBus()
    monkeypatch.setattr(main, "bus", capturing_bus)

    generated_payload = {"type": "video", "prompt": "waves", field: value}
    jobs_params = {"prompt": "waves", field: value}
    generated = client.post("/v1/generate", json=generated_payload)
    enqueued = client.post(
        "/v1/jobs",
        json={"type": "video", "params": jobs_params},
    )

    for response in (generated, enqueued):
        assert response.status_code == 400
        assert response.json()["detail"] == detail
    assert capturing_bus.jobs == []


@pytest.mark.parametrize("field", ["model", "messages", "workflow"])
@pytest.mark.parametrize("value", [None, 7])
def test_forbidden_declared_video_fields_reach_the_common_normalizer(
    monkeypatch,
    field,
    value,
):
    capturing_bus = CapturingBus()
    monkeypatch.setattr(main, "bus", capturing_bus)

    responses = post_video_to_both_entry_points(field, value)

    for response in responses:
        assert response.status_code == 400
        assert response.json()["detail"] == f"unsupported video parameter: {field}"
    assert capturing_bus.jobs == []


@pytest.mark.parametrize("prompt", [7, ["make a video"]])
def test_inferred_type_rejects_non_string_prompt_without_calling_classifier(
    monkeypatch,
    prompt,
):
    classifier = Mock(side_effect=AssertionError("classifier called"))
    monkeypatch.setattr(main, "classify_generate_intent", classifier)

    response = client.post("/v1/generate", json={"prompt": prompt})

    assert response.status_code == 422
    classifier.assert_not_called()


@pytest.mark.parametrize(
    ("request_type", "field", "value"),
    [
        ("image", "model", 7),
        ("image", "messages", 7),
        ("chat", "prompt", 7),
        ("chat", "workflow", 7),
        ("chat", "seed", "bad"),
    ],
)
def test_non_video_requests_retain_generate_request_field_validation(
    request_type,
    field,
    value,
):
    payload = {"type": request_type, field: value}
    if request_type == "image":
        payload["prompt"] = "a still life"
    else:
        payload["model"] = "local-llm"
        payload["messages"] = [{"role": "user", "content": "hello"}]

    response = client.post("/v1/generate", json=payload)

    assert response.status_code == 422
    assert response.json()["detail"][0]["loc"] == ["body", field]


def openapi_types(property_schema):
    variants = property_schema.get("anyOf", [property_schema])
    return {variant.get("type") for variant in variants}


def test_generate_request_openapi_retains_established_field_types():
    schema = main.app.openapi()["components"]["schemas"]["GenerateRequest"]
    properties = schema["properties"]

    assert openapi_types(properties["model"]) == {"string", "null"}
    assert openapi_types(properties["messages"]) == {"array", "null"}
    assert openapi_types(properties["prompt"]) == {"string", "null"}
    assert openapi_types(properties["workflow"]) == {"string", "null"}
    assert openapi_types(properties["seed"]) == {"integer", "null"}
    assert openapi_types(properties["preset"]) == {"string", "null"}


def make_job(status, *, result=None, error=None):
    now = datetime(2026, 8, 2, 12, 0, 0)
    return Job(
        id="video-job",
        type="video",
        status=status,
        params={"prompt": "waves", "preset": "fast", "seed": 4},
        result=result,
        error=error,
        created_at=now,
        updated_at=now,
    )


class MemoryKV:
    def __init__(self, job=None):
        self.value = job.model_dump_json().encode() if job else None
        self.revision = 1
        self.update_calls = []

    async def get(self, key):
        if self.value is None:
            raise KeyNotFoundError()
        return SimpleNamespace(value=self.value, revision=self.revision)

    async def update(self, key, value, *, last):
        self.update_calls.append((key, value, last))
        if last != self.revision:
            raise KeyWrongLastSequenceError("wrong last sequence")
        self.value = value
        self.revision += 1
        return self.revision


def bus_with_kv(kv):
    job_bus = JobBus()
    job_bus.kv = kv
    return job_bus


@pytest.mark.parametrize(
    ("initial", "expected"),
    [("queued", "cancelled"), ("running", "cancel_requested")],
)
def test_cancel_endpoint_transitions_active_jobs(monkeypatch, initial, expected):
    kv = MemoryKV(make_job(initial))
    monkeypatch.setattr(main, "bus", bus_with_kv(kv))

    response = client.post("/v1/jobs/video-job/cancel")

    assert response.status_code == 200
    assert response.json()["status"] == expected
    assert len(kv.update_calls) == 1


@pytest.mark.parametrize("status", ["done", "error", "cancelled"])
def test_cancel_endpoint_is_idempotent_for_terminal_jobs(monkeypatch, status):
    result = {"files": ["finished.mp4"]}
    error = "render failed"
    kv = MemoryKV(make_job(status, result=result, error=error))
    monkeypatch.setattr(main, "bus", bus_with_kv(kv))

    response = client.post("/v1/jobs/video-job/cancel")

    assert response.status_code == 200
    body = response.json()
    assert body["status"] == status
    assert body["result"] == result
    assert body["error"] == error
    assert kv.update_calls == []


def test_cancel_endpoint_is_idempotent_while_cancel_is_requested(monkeypatch):
    kv = MemoryKV(make_job("cancel_requested"))
    monkeypatch.setattr(main, "bus", bus_with_kv(kv))

    response = client.post("/v1/jobs/video-job/cancel")

    assert response.status_code == 200
    assert response.json()["status"] == "cancel_requested"
    assert kv.update_calls == []


def test_cancel_missing_job_returns_404(monkeypatch):
    monkeypatch.setattr(main, "bus", bus_with_kv(MemoryKV()))

    response = client.post("/v1/jobs/missing/cancel")

    assert response.status_code == 404


class OneConflictKV(MemoryKV):
    async def update(self, key, value, *, last):
        self.update_calls.append((key, value, last))
        if len(self.update_calls) == 1:
            newer = make_job("done", result={"files": ["newer.mp4"]})
            self.value = newer.model_dump_json().encode()
            self.revision += 1
            raise KeyWrongLastSequenceError("wrong last sequence")
        return await super().update(key, value, last=last)


def test_revision_conflict_retries_without_overwriting_new_terminal_state():
    kv = OneConflictKV(make_job("running"))

    cancelled = asyncio.run(bus_with_kv(kv).cancel("video-job"))

    assert cancelled.status == "done"
    assert cancelled.result == {"files": ["newer.mp4"]}
    assert len(kv.update_calls) == 1
    stored = Job.model_validate_json(kv.value.decode())
    assert stored.status == "done"


class AlwaysConflictKV(MemoryKV):
    async def update(self, key, value, *, last):
        self.update_calls.append((key, value, last))
        self.revision += 1
        raise KeyWrongLastSequenceError("wrong last sequence")


def test_revision_conflict_retries_at_most_three_times():
    kv = AlwaysConflictKV(make_job("running"))

    with pytest.raises(KeyWrongLastSequenceError):
        asyncio.run(bus_with_kv(kv).cancel("video-job"))

    assert len(kv.update_calls) == 3
