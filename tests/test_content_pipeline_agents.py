"""New orchestrator agents for the content pipeline are registered with
the expected names and are wired to the local-llm model."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "orchestrator"))

from agents import AGENTS  # noqa: E402


def test_script_and_storyboard_agents_are_registered():
    for name in ("script-outline", "script-expand", "script-polish", "storyboard"):
        assert name in AGENTS, f"{name} is not registered in AGENTS"


def test_pipeline_agents_use_on_demand_hermes():
    for name in ("script-outline", "script-expand", "script-polish", "storyboard"):
        assert AGENTS[name].model.model_name == "local-hermes"


def test_storyboard_has_larger_response_budget():
    assert AGENTS["storyboard"].model_settings == {"max_tokens": 4096}


def test_storyboard_system_prompt_demands_json_only():
    agent = AGENTS["storyboard"]
    prompt = agent._system_prompts[0] if hasattr(agent, "_system_prompts") else ""
    # pydantic-ai stores the static system prompt differently across
    # versions; fall back to the model's own instructions attribute.
    prompt = prompt or getattr(agent, "_instructions", "")
    assert "JSON" in prompt
    assert "media_type" in prompt
