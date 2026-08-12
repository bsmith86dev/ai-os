"""Behavioral tests for POST /v1/generate."""

from unittest.mock import AsyncMock, patch

from fastapi.testclient import TestClient

from tests.hermetic_orchestrator import load_hermetic_orchestrator_main


main = load_hermetic_orchestrator_main()
client = TestClient(main.app, raise_server_exceptions=False)


def _completion(content: str):
    return {"choices": [{"message": {"role": "assistant", "content": content}}]}


def test_generate_without_type_or_prompt_returns_400():
    response = client.post("/v1/generate", json={})

    assert response.status_code == 400


def test_bare_image_prompt_submits_existing_image_job():
    with patch.object(main, "bus") as mock_bus:
        mock_bus.submit = AsyncMock(return_value=None)
        response = client.post(
            "/v1/generate",
            json={"prompt": "draw me a small robot"},
        )

    assert response.status_code == 200
    assert response.json()["type"] == "image"
    assert response.json()["status"] == "queued"
    submitted_job = mock_bus.submit.await_args.args[0]
    assert submitted_job.params["prompt"] == "draw me a small robot"


def test_bare_video_prompt_submits_existing_video_job():
    with patch.object(main, "bus") as mock_bus:
        mock_bus.submit = AsyncMock(return_value=None)
        response = client.post(
            "/v1/generate",
            json={"prompt": "make a video of the ocean"},
        )

    assert response.status_code == 200
    assert response.json()["type"] == "video"
    assert response.json()["status"] == "queued"
    submitted_job = mock_bus.submit.await_args.args[0]
    assert submitted_job.params["prompt"] == "make a video of the ocean"


def test_bare_chat_prompt_routes_to_cpu_local_llm():
    with patch.object(main, "route", return_value=_completion("Paris")) as mock_route:
        response = client.post(
            "/v1/generate",
            json={"prompt": "what is the capital of France?"},
        )

    assert response.status_code == 200
    assert response.json()["choices"][0]["message"]["content"] == "Paris"
    args, kwargs = mock_route.call_args
    assert args[0] == "local-llm"
    assert args[1] == [
        {"role": "user", "content": "what is the capital of France?"}
    ]
    assert kwargs["gpu_lane"] == "CPU"


def test_explicit_image_type_bypasses_classification():
    with (
        patch.object(main, "classify_generate_intent", create=True) as classifier,
        patch.object(main, "bus") as mock_bus,
    ):
        mock_bus.submit = AsyncMock(return_value=None)
        response = client.post(
            "/v1/generate",
            json={"type": "image", "prompt": "a cat"},
        )

    assert response.status_code == 200
    classifier.assert_not_called()


def test_explicit_chat_still_dispatches_with_user_text():
    with patch.object(main, "route", return_value=_completion("done")) as mock_route:
        response = client.post(
            "/v1/generate",
            json={
                "type": "chat",
                "model": "local-coder",
                "messages": [{"role": "user", "content": "fix this function"}],
            },
        )

    assert response.status_code == 200
    args, kwargs = mock_route.call_args
    assert args[0] == "local-coder"
    assert kwargs["gpu_lane"] == "CODER"


def test_explicit_chat_still_requires_model_and_messages():
    with patch.object(main, "route") as mock_route:
        response = client.post(
            "/v1/generate",
            json={"type": "chat", "prompt": "hello"},
        )

    assert response.status_code == 400
    mock_route.assert_not_called()
