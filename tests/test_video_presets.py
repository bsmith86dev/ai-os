"""Contracts for fixed, caller-independent text-to-video workflows."""

import copy
import json
import sys
import uuid
from dataclasses import FrozenInstanceError
from pathlib import Path

import pytest


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
JOB_WORKER_ROOT = REPOSITORY_ROOT / "services" / "job-worker"
sys.path.insert(0, str(JOB_WORKER_ROOT))


import video_presets
from video_presets import PRESETS, VideoPreset, build_workflow, get_preset


EXPECTED_PRESETS = {
    "fast": {
        "workflow": "wan21_t2v_fast_api.json",
        "model": "wan2.1_t2v_1.3B_fp16.safetensors",
        "encoder": "umt5_xxl_fp8_e4m3fn_scaled.safetensors",
        "width": 832,
        "height": 480,
        "frames": 81,
        "fps": 16,
        "steps": 30,
        "cfg": 6,
        "positive_node": "6",
        "seed_node": "3",
        "timeout_seconds": 1800,
        "latent_node": "40",
        "create_video_node": "49",
        "output_node": "50",
        "latent_class": "EmptyHunyuanLatentVideo",
        "vae": "wan_2.1_vae.safetensors",
    },
    "quality": {
        "workflow": "wan22_t2v_quality_api.json",
        "model": "wan2.2_ti2v_5B_fp16.safetensors",
        "encoder": "umt5_xxl_fp8_e4m3fn_scaled.safetensors",
        "width": 1280,
        "height": 704,
        "frames": 81,
        "fps": 24,
        "steps": 20,
        "cfg": 5,
        "positive_node": "6",
        "seed_node": "3",
        "timeout_seconds": 3600,
        "latent_node": "55",
        "create_video_node": "57",
        "output_node": "58",
        "latent_class": "Wan22ImageToVideoLatent",
        "vae": "wan2.2_vae.safetensors",
    },
}


def _load_source(preset: VideoPreset) -> dict:
    path = REPOSITORY_ROOT / "comfyui" / "workflows" / preset.workflow
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def _assert_mutated_source_is_rejected(
    monkeypatch,
    tmp_path,
    name,
    mutate,
):
    preset = get_preset(name)
    graph = _load_source(preset)
    mutate(graph, preset)
    (tmp_path / preset.workflow).write_text(json.dumps(graph), encoding="utf-8")
    monkeypatch.setattr(video_presets, "WORKFLOWS_DIR", tmp_path)

    with pytest.raises(ValueError, match=f"^invalid {name} workflow:"):
        build_workflow(name, "waves", 1, str(uuid.uuid4()))


def test_registry_exposes_only_the_two_fixed_presets():
    assert set(PRESETS) == {"fast", "quality"}
    assert get_preset("fast") is PRESETS["fast"]
    assert get_preset("quality") is PRESETS["quality"]

    with pytest.raises(ValueError, match="^unknown video preset: custom$"):
        get_preset("custom")
    with pytest.raises(ValueError, match=r"^unknown video preset: \.\./fast$"):
        get_preset("../fast")


def test_registry_records_are_immutable():
    with pytest.raises(FrozenInstanceError):
        PRESETS["fast"].fps = 99
    with pytest.raises(TypeError):
        PRESETS["custom"] = PRESETS["fast"]


@pytest.mark.parametrize("name", ["fast", "quality"])
def test_preset_metadata_and_graph_match_the_execution_contract(name):
    expected = EXPECTED_PRESETS[name]
    preset = get_preset(name)
    graph = _load_source(preset)

    for field in (
        "workflow",
        "model",
        "encoder",
        "vae",
        "width",
        "height",
        "frames",
        "fps",
        "steps",
        "cfg",
        "positive_node",
        "seed_node",
        "timeout_seconds",
    ):
        assert getattr(preset, field) == expected[field]

    for node_id in (
        preset.positive_node,
        preset.seed_node,
        preset.latent_node,
        preset.create_video_node,
        preset.output_node,
    ):
        assert node_id in graph

    assert graph[preset.positive_node]["class_type"] == "CLIPTextEncode"
    assert graph[preset.seed_node]["class_type"] == "KSampler"
    assert graph[preset.latent_node]["class_type"] == expected["latent_class"]
    assert graph[preset.create_video_node]["class_type"] == "CreateVideo"
    assert graph[preset.output_node]["class_type"] == "SaveVideo"

    assert graph["37"]["inputs"]["unet_name"] == expected["model"]
    assert graph["38"]["inputs"] == {
        "clip_name": "umt5_xxl_fp8_e4m3fn_scaled.safetensors",
        "type": "wan",
        "device": "default",
    }
    assert graph["39"]["inputs"]["vae_name"] == expected["vae"]
    assert graph[preset.latent_node]["inputs"]["width"] == expected["width"]
    assert graph[preset.latent_node]["inputs"]["height"] == expected["height"]
    assert graph[preset.latent_node]["inputs"]["length"] == expected["frames"]
    assert graph[preset.latent_node]["inputs"]["batch_size"] == 1
    assert graph[preset.create_video_node]["inputs"]["fps"] == expected["fps"]
    assert graph[preset.seed_node]["inputs"]["steps"] == expected["steps"]
    assert graph[preset.seed_node]["inputs"]["cfg"] == expected["cfg"]
    assert graph[preset.output_node]["inputs"]["filename_prefix"] == (
        "video/aios_video"
    )


@pytest.mark.parametrize("name", ["fast", "quality"])
def test_api_graph_uses_a_literal_seed_without_frontend_only_seed_control(name):
    preset = get_preset(name)
    sampler_inputs = _load_source(preset)[preset.seed_node]["inputs"]

    assert sampler_inputs["seed"] == 0
    assert "control_after_generate" not in sampler_inputs


def test_quality_is_text_only_and_omits_the_optional_image_input():
    graph = _load_source(get_preset("quality"))

    assert "start_image" not in graph["55"]["inputs"]
    assert all(node["class_type"] != "LoadImage" for node in graph.values())


@pytest.mark.parametrize("name", ["fast", "quality"])
def test_builder_changes_only_job_scoped_inputs_and_returns_deep_copies(name):
    preset = get_preset(name)
    source = _load_source(preset)
    job_id = str(uuid.uuid4())
    first = build_workflow(name, "a red kite over a lake", 1234, job_id)

    expected = copy.deepcopy(source)
    expected[preset.positive_node]["inputs"]["text"] = "a red kite over a lake"
    expected[preset.seed_node]["inputs"]["seed"] = 1234
    expected[preset.output_node]["inputs"]["filename_prefix"] = (
        f"video/aios_video_{job_id}"
    )
    assert first == expected

    first[preset.positive_node]["inputs"]["text"] = "mutated"
    second = build_workflow(name, "a blue boat at dusk", 5678, job_id)
    assert second[preset.positive_node]["inputs"]["text"] == "a blue boat at dusk"
    assert _load_source(preset) == source


@pytest.mark.parametrize(
    "job_id",
    ["../escape", "abc/def", r"C:\\temp", "/absolute", ".."],
)
def test_builder_rejects_unsafe_output_basenames(job_id):
    with pytest.raises(ValueError, match="^invalid video job id$"):
        build_workflow("fast", "waves", 1, job_id)


def test_builder_rejects_a_registry_workflow_with_an_invalid_shape(
    monkeypatch,
    tmp_path,
):
    preset = get_preset("fast")
    malformed = _load_source(preset)
    del malformed[preset.positive_node]
    (tmp_path / preset.workflow).write_text(json.dumps(malformed), encoding="utf-8")
    monkeypatch.setattr(video_presets, "WORKFLOWS_DIR", tmp_path)

    with pytest.raises(ValueError, match="^invalid fast workflow:"):
        build_workflow("fast", "waves", 1, str(uuid.uuid4()))


@pytest.mark.parametrize("name", ["fast", "quality"])
def test_builder_rejects_an_unexpected_execution_node(monkeypatch, tmp_path, name):
    def add_node(graph, _preset):
        graph["999"] = {
            "class_type": "PreviewImage",
            "inputs": {"images": ["8", 0]},
        }

    _assert_mutated_source_is_rejected(
        monkeypatch,
        tmp_path,
        name,
        add_node,
    )


@pytest.mark.parametrize(
    ("node_id", "correct_class"),
    [
        ("37", "UNETLoader"),
        ("38", "CLIPLoader"),
        ("39", "VAELoader"),
        ("8", "VAEDecode"),
        ("48", "ModelSamplingSD3"),
    ],
)
def test_builder_rejects_wrong_loader_decode_or_sampling_classes(
    monkeypatch,
    tmp_path,
    node_id,
    correct_class,
):
    def change_class(graph, _preset):
        assert graph[node_id]["class_type"] == correct_class
        graph[node_id]["class_type"] = "KSampler"

    _assert_mutated_source_is_rejected(
        monkeypatch,
        tmp_path,
        "fast",
        change_class,
    )


@pytest.mark.parametrize("output_index", [1, -1, "0"])
def test_builder_rejects_nonzero_or_invalid_output_indexes(
    monkeypatch,
    tmp_path,
    output_index,
):
    def change_output_index(graph, _preset):
        graph["6"]["inputs"]["clip"] = ["38", output_index]

    _assert_mutated_source_is_rejected(
        monkeypatch,
        tmp_path,
        "fast",
        change_output_index,
    )


def test_builder_rejects_a_dangling_node_reference(monkeypatch, tmp_path):
    def make_dangling(graph, _preset):
        graph["6"]["inputs"]["clip"] = ["999", 0]

    _assert_mutated_source_is_rejected(
        monkeypatch,
        tmp_path,
        "fast",
        make_dangling,
    )


@pytest.mark.parametrize(
    ("name", "node_id", "input_name", "wrong_source"),
    [
        ("fast", "48", "model", ["38", 0]),
        ("fast", "3", "model", ["37", 0]),
        ("fast", "6", "clip", ["37", 0]),
        ("fast", "7", "clip", ["39", 0]),
        ("fast", "3", "positive", ["7", 0]),
        ("fast", "3", "negative", ["6", 0]),
        ("fast", "3", "latent_image", ["8", 0]),
        ("fast", "8", "samples", ["40", 0]),
        ("fast", "8", "vae", ["38", 0]),
        ("fast", "49", "images", ["3", 0]),
        ("fast", "50", "video", ["8", 0]),
        ("quality", "55", "vae", ["38", 0]),
    ],
)
def test_builder_rejects_wrong_semantic_connections(
    monkeypatch,
    tmp_path,
    name,
    node_id,
    input_name,
    wrong_source,
):
    def change_source(graph, _preset):
        graph[node_id]["inputs"][input_name] = wrong_source

    _assert_mutated_source_is_rejected(
        monkeypatch,
        tmp_path,
        name,
        change_source,
    )


@pytest.mark.parametrize(
    ("name", "node", "input_name", "wrong_value"),
    [
        ("fast", "37", "unet_name", "other.safetensors"),
        ("quality", "37", "unet_name", "other.safetensors"),
        ("fast", "38", "clip_name", "other.safetensors"),
        ("fast", "39", "vae_name", "other.safetensors"),
        ("quality", "39", "vae_name", "other.safetensors"),
        ("fast", "3", "seed", 7),
        ("fast", "3", "steps", 29),
        ("quality", "3", "steps", 19),
        ("fast", "3", "cfg", 7),
        ("quality", "3", "cfg", 6),
        ("fast", "40", "width", 864),
        ("fast", "40", "height", 496),
        ("fast", "40", "length", 77),
        ("fast", "40", "batch_size", 2),
        ("quality", "55", "width", 1312),
        ("quality", "55", "height", 736),
        ("quality", "55", "length", 77),
        ("quality", "55", "batch_size", 2),
        ("fast", "48", "shift", 7),
        ("fast", "49", "fps", 17),
        ("quality", "57", "fps", 25),
        ("fast", "50", "filename_prefix", "video/other"),
    ],
)
def test_builder_rejects_changes_to_fixed_models_or_numeric_contract(
    monkeypatch,
    tmp_path,
    name,
    node,
    input_name,
    wrong_value,
):
    def change_contract(graph, _preset):
        graph[node]["inputs"][input_name] = wrong_value

    _assert_mutated_source_is_rejected(
        monkeypatch,
        tmp_path,
        name,
        change_contract,
    )


@pytest.mark.parametrize(
    ("name", "node", "input_name", "value"),
    [
        ("fast", "3", "control_after_generate", "fixed"),
        ("fast", "49", "audio", ["8", 0]),
        ("quality", "55", "start_image", ["8", 0]),
    ],
)
def test_builder_rejects_unexpected_inputs_that_change_execution(
    monkeypatch,
    tmp_path,
    name,
    node,
    input_name,
    value,
):
    def add_input(graph, _preset):
        graph[node]["inputs"][input_name] = value

    _assert_mutated_source_is_rejected(
        monkeypatch,
        tmp_path,
        name,
        add_input,
    )
