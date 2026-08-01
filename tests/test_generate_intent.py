import pytest

from orchestrator.generate_intent import classify_generate_intent


@pytest.mark.parametrize(
    "prompt",
    [
        "draw me a cat",
        "generate an image of a mountain",
        "create a logo for my project",
        "an illustration of a moonlit forest",
    ],
)
def test_generation_commands_classify_as_image(prompt):
    assert classify_generate_intent(prompt) == "image"


@pytest.mark.parametrize(
    "prompt",
    [
        "make a video of the ocean",
        "create an animation of a robot",
        "animate this character walking",
        "a clip of a train arriving",
    ],
)
def test_generation_commands_classify_as_video(prompt):
    assert classify_generate_intent(prompt) == "video"


@pytest.mark.parametrize(
    "prompt",
    [
        "what is image compression?",
        "tell me how to make a video",
        "write a poem about mountains",
        "compare photo and video codecs",
        "render a React component",
        "",
        "   ",
    ],
)
def test_ambiguous_or_informational_prompts_default_to_chat(prompt):
    assert classify_generate_intent(prompt) == "chat"
