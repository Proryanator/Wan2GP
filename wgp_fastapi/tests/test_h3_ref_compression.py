"""Service test for h3_ref_compression flag in the i2v endpoint.

This test verifies that the h3_ref_compression flag correctly sets custom_settings.h3_reference_compression
when used with MiniMax H3 models, and is ignored for non-H3 models.

To run: python -m pytest wgp_fastapi/tests/test_h3_ref_compression.py
"""

import sys
from pathlib import Path

# Add project root to path
project_root = Path(__file__).resolve().parents[2]
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from wgp_fastapi.models.i2v import I2VVideoModel, ImageToVideoRequest


def test_h3_ref_compression_on():
    """Test that h3_ref_compression='on' sets custom_settings correctly."""
    req = ImageToVideoRequest(
        prompt="test prompt",
        seed=42,
        num_inference_steps=8,
        width=480,
        height=848,
        batch_size=1,
        model=I2VVideoModel.MINIMAX_H3_FL2VA,
        video_length=16,
        guidance_scale=1,
        fps=12,
        h3_ref_compression="on",
    )
    settings = req.to_wgp_settings()
    assert settings.get("custom_settings") is not None
    assert settings["custom_settings"].get("h3_reference_compression") == "on"


def test_h3_ref_compression_strong():
    """Test that h3_ref_compression='strong' sets custom_settings correctly."""
    req = ImageToVideoRequest(
        prompt="test prompt",
        seed=42,
        num_inference_steps=8,
        width=480,
        height=848,
        batch_size=1,
        model=I2VVideoModel.MINIMAX_H3_FL2VA,
        video_length=16,
        guidance_scale=1,
        fps=12,
        h3_ref_compression="strong",
    )
    settings = req.to_wgp_settings()
    assert settings.get("custom_settings") is not None
    assert settings["custom_settings"].get("h3_reference_compression") == "strong"


def test_h3_ref_compression_pruned_model():
    """Test that h3_ref_compression works with the pruned H3 model."""
    req = ImageToVideoRequest(
        prompt="test prompt",
        seed=42,
        num_inference_steps=8,
        width=480,
        height=848,
        batch_size=1,
        model=I2VVideoModel.MINIMAX_H3_FL2VA_PRUNED,
        video_length=16,
        guidance_scale=1,
        fps=12,
        h3_ref_compression="on",
    )
    settings = req.to_wgp_settings()
    assert settings.get("custom_settings") is not None
    assert settings["custom_settings"].get("h3_reference_compression") == "on"


def test_h3_ref_compression_ignored_for_non_h3_models():
    """Test that h3_ref_compression is ignored for non-H3 models."""
    req = ImageToVideoRequest(
        prompt="test prompt",
        seed=42,
        num_inference_steps=8,
        width=480,
        height=848,
        batch_size=1,
        model=I2VVideoModel.WAN2_2_I2V_14B_ENHANCED_LIGHTNING_V2,
        video_length=16,
        guidance_scale=1,
        fps=12,
        h3_ref_compression="on",
    )
    settings = req.to_wgp_settings()
    # custom_settings should be None for non-H3 models
    assert settings.get("custom_settings") is None


def test_h3_ref_compression_default_off():
    """Test that h3_ref_compression defaults to None (off)."""
    req = ImageToVideoRequest(
        prompt="test prompt",
        seed=42,
        num_inference_steps=8,
        width=480,
        height=848,
        batch_size=1,
        model=I2VVideoModel.MINIMAX_H3_FL2VA,
        video_length=16,
        guidance_scale=1,
        fps=12,
    )
    settings = req.to_wgp_settings()
    assert settings.get("custom_settings") is None


def test_h3_ref_compression_invalid_value_defaults_to_off():
    """Test that an invalid h3_ref_compression value results in 'off' being set."""
    req = ImageToVideoRequest(
        prompt="test prompt",
        seed=42,
        num_inference_steps=8,
        width=480,
        height=848,
        batch_size=1,
        model=I2VVideoModel.MINIMAX_H3_FL2VA,
        video_length=16,
        guidance_scale=1,
        fps=12,
        h3_ref_compression="invalid_value",
    )
    settings = req.to_wgp_settings()
    # Invalid values are treated as "off"
    assert settings.get("custom_settings") is not None
    assert settings["custom_settings"].get("h3_reference_compression") == "off"


if __name__ == "__main__":
    test_h3_ref_compression_on()
    print("test_h3_ref_compression_on: PASSED")
    
    test_h3_ref_compression_strong()
    print("test_h3_ref_compression_strong: PASSED")
    
    test_h3_ref_compression_pruned_model()
    print("test_h3_ref_compression_pruned_model: PASSED")
    
    test_h3_ref_compression_ignored_for_non_h3_models()
    print("test_h3_ref_compression_ignored_for_non_h3_models: PASSED")
    
    test_h3_ref_compression_default_off()
    print("test_h3_ref_compression_default_off: PASSED")
    
    test_h3_ref_compression_invalid_value_defaults_to_off()
    print("test_h3_ref_compression_invalid_value_defaults_to_off: PASSED")
    
    print("\nAll tests passed!")
