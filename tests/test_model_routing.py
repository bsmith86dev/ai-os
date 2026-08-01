import pytest

from orchestrator.model_routing import select_model_route


@pytest.mark.parametrize(
    ("model", "expected"),
    [
        ("local-llm", ("local-llm", "CPU")),
        ("unknown-client-default", ("local-llm", "CPU")),
        ("local-hermes-ollama", ("local-hermes-ollama", "CPU")),
        ("local-hermes", ("local-hermes", "HERMES")),
        ("local-coder", ("local-coder", "CODER")),
        ("local-vision", ("local-vision", "VISION")),
        ("local-reasoner", ("local-reasoner", "CPU")),
        ("local-agent", ("local-agent", "CPU")),
        ("local-vision-heavy", ("local-vision-heavy", "CPU")),
    ],
)
def test_select_model_route_returns_expected_model_and_lane(model, expected):
    assert select_model_route(model) == expected
