"""Request-driven model and GPU-lane selection."""


def select_model_route(model: str) -> tuple[str, str]:
    value = model.lower()
    if value == "local-hermes-ollama":
        return "local-hermes-ollama", "CPU"
    if "vision-heavy" in value:
        return "local-vision-heavy", "CPU"
    if "vision" in value:
        return "local-vision", "VISION"
    if "coder" in value:
        return "local-coder", "CODER"
    if "reasoner" in value:
        return "local-reasoner", "CPU"
    if "agent" in value or "gpt-oss" in value:
        return "local-agent", "CPU"
    if "hermes" in value:
        return "local-hermes", "HERMES"
    return "local-llm", "CPU"
