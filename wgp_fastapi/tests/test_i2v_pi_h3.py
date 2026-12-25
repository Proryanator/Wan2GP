"""pi-H3 (MiniMax H3 DWD) support in the image-to-video API."""

import pytest

from wgp_fastapi.models.i2v import (
    I2V_MODEL_TYPE_MAP,
    I2VVideoModel,
    ImageToVideoRequest,
    PI_H3_MODELS,
    PiH3Release,
)


PI_H3_MODEL_IDS = [model.value for model in PI_H3_MODELS]


def make_request(model: str, **overrides) -> ImageToVideoRequest:
    fields = dict(
        prompt="A radio telescope under the rain",
        seed=1,
        num_inference_steps=4,
        width=832,
        height=480,
        batch_size=1,
        model=model,
        video_length=81,
        guidance_scale=1.0,
        fps=16,
    )
    fields.update(overrides)
    return ImageToVideoRequest(**fields)


@pytest.mark.parametrize("model_id", PI_H3_MODEL_IDS)
def test_pi_h3_model_ids_map_to_a_wan_group_model_type(model_id):
    assert model_id in I2V_MODEL_TYPE_MAP
    assert I2V_MODEL_TYPE_MAP[model_id].startswith("minimax_h3_fl2va")


@pytest.mark.parametrize("model_id", PI_H3_MODEL_IDS)
def test_pi_h3_uses_the_h3_schedule_without_accelerators(model_id):
    settings = make_request(model_id, accelerator_profile=True, first_block_cache=True, prompt_enhancer=True).to_wgp_settings(
        image_start_path="/tmp/start.png"
    )

    assert settings["sample_solver"] == "euler"
    assert settings["flow_shift"] == 12
    assert settings["guidance_scale"] == 1
    assert settings["guidance_phases"] == 0
    # pi-H3 loads its own DWD LoRA and skips no steps, so no accelerator or cache is applied
    assert "activated_loras" not in settings
    assert "skip_steps_cache_type" not in settings
    # H3 prompt enhancement still rewrites the prompt for the model's structured format
    assert settings["prompt_enhancer"] == "T"
    assert settings["image_prompt_type"] == "S"


@pytest.mark.parametrize("release, expected", [(PiH3Release.V1_5, None), (PiH3Release.V1_0, "pi_release=1_0")])
def test_pi_h3_release_selects_the_matching_modules(release, expected):
    settings = make_request(PI_H3_MODEL_IDS[0], pi_h3_release=release).to_wgp_settings()

    assert ("config" in settings) == (expected is not None)
    if expected:
        assert settings["config"] == expected


def test_release_without_a_pi_h3_model_is_ignored():
    settings = make_request("minimax_h3_fl2va_pruned", pi_h3_release=PiH3Release.V1_0).to_wgp_settings()

    assert "config" not in settings


def test_reference_compression_still_applies_to_pi_h3():
    settings = make_request(PI_H3_MODEL_IDS[0], h3_ref_compression="strong").to_wgp_settings()

    assert settings["custom_settings"]["h3_reference_compression"] == "strong"


def test_other_models_keep_their_existing_defaults():
    settings = make_request("wan2_2_i2v_14b_enhanced_lightning_v2").to_wgp_settings()

    assert settings["model_type"] == "i2v_2_2_Enhanced_Lightning_v2"
    assert settings["sample_solver"] == "unipc"
    assert settings["guidance_phases"] == 2


def test_fl2va_accelerator_profile_is_unchanged():
    settings = make_request("minimax_h3_fl2va_pruned", accelerator_profile=True).to_wgp_settings()

    assert len(settings["activated_loras"]) == 1
    assert settings["num_inference_steps"] == 4


@pytest.mark.parametrize(
    "model_id, batch_size, form_fields, expected_detail",
    [
        (PI_H3_MODEL_IDS[0], 1, {"accelerator_profile": "true"}, "accelerator_profile"),
        (PI_H3_MODEL_IDS[0], 1, {"first_block_cache": "true"}, "first_block_cache"),
        (PI_H3_MODEL_IDS[0], 2, {}, "batch_size"),
        (PI_H3_MODEL_IDS[-1], 3, {"accelerator_profile": "true"}, "accelerator_profile, batch_size"),
        (PI_H3_MODEL_IDS[0], 1, {"pi_h3_release": "2.0"}, "Unsupported pi_H3_release"),
        ("minimax_h3_fl2va_pruned", 2, {}, None),
    ],
)
def test_i2v_endpoint_validates_pi_h3_options(client, model_id, batch_size, form_fields, expected_detail):
    response = client.post(
        "/api/v1/i2v",
        params={
            "prompt": "A radio telescope under the rain",
            "seed": 1,
            "num_inference_steps": 4,
            "width": 832,
            "height": 480,
            "batch_size": batch_size,
            "video_length": 81,
            "guidance_scale": 1.0,
            "fps": 16,
            "model": model_id,
        },
        data=form_fields,
    )

    if expected_detail is None:
        assert response.status_code == 200, response.text
        assert response.json()["task_id"] == "task-i2v"
    else:
        assert response.status_code == 422, response.text
        for offending_option in expected_detail.split(", "):
            assert offending_option in response.text


def test_pi_h3_release_is_documented():
    schema = ImageToVideoRequest.model_json_schema()

    assert set(PI_H3_MODEL_IDS) <= set(schema["$defs"]["I2VVideoModel"]["enum"])
    assert {release.value for release in PiH3Release} == set(schema["$defs"]["PiH3Release"]["enum"])