"""
Pydantic models for Qwen Image 2.1 text-to-image and image editing endpoint.

Supports Qwen Image 2.1 (base), Turbo, DWD, and Viggle Image Swap variants.
"""

from enum import Enum
from typing import Optional
import uuid
from pydantic import BaseModel, Field


# Mapping from API model IDs to WanGP model_type strings
QWEN_IMAGE_MODEL_TYPE_MAP = {
    "qwen_image_21_7B": "qwen_image_21_7B",
    "qwen_image_21_turbo_7B": "qwen_image_21_turbo_7B",
    "qwen_image_21_turbo_7B_dwd": "qwen_image_21_turbo_7B_dwd",
    "qwen_image_21_viggle_image_swap": "qwen_image_21_viggle_image_swap",
}

VIGGLE_MODELS = {"qwen_image_21_viggle_image_swap"}


class QwenImageModel(str, Enum):
    """Supported models for Qwen Image 2.1 generation."""

    QWEN_IMAGE_21_7B = "qwen_image_21_7B"
    QWEN_IMAGE_21_TURBO_7B = "qwen_image_21_turbo_7B"
    QWEN_IMAGE_21_TURBO_7B_DWD = "qwen_image_21_turbo_7B_dwd"
    QWEN_IMAGE_21_VIGGLE_IMAGE_SWAP = "qwen_image_21_viggle_image_swap"

    @property
    def model_type(self) -> str:
        """Get the WanGP model_type string for this model."""
        return QWEN_IMAGE_MODEL_TYPE_MAP.get(self.value, self.value)

    @property
    def default_guidance_scale(self) -> float:
        """Default guidance scale for this model variant."""
        if self in (
            QwenImageModel.QWEN_IMAGE_21_TURBO_7B,
            QwenImageModel.QWEN_IMAGE_21_TURBO_7B_DWD,
            QwenImageModel.QWEN_IMAGE_21_VIGGLE_IMAGE_SWAP,
        ):
            return 1.0
        return 4.0

    @property
    def default_num_inference_steps(self) -> int:
        """Default inference steps for this model variant."""
        if self == QwenImageModel.QWEN_IMAGE_21_TURBO_7B_DWD:
            return 8  # DWD locked to 8 steps
        if self == QwenImageModel.QWEN_IMAGE_21_VIGGLE_IMAGE_SWAP:
            return 6
        if self == QwenImageModel.QWEN_IMAGE_21_TURBO_7B:
            return 8
        return 40

    @property
    def default_sample_solver(self) -> str:
        """Default sample solver for this model variant."""
        if self == QwenImageModel.QWEN_IMAGE_21_VIGGLE_IMAGE_SWAP:
            return "viggle_v02"
        return "qwen21_turbo"

    @property
    def supports_inpainting(self) -> bool:
        """Whether this model variant supports inpainting."""
        return self not in (
            QwenImageModel.QWEN_IMAGE_21_TURBO_7B_DWD,
            QwenImageModel.QWEN_IMAGE_21_VIGGLE_IMAGE_SWAP,
        )

    @property
    def supports_rgba(self) -> bool:
        """Whether this model variant supports RGBA output."""
        return self not in (
            QwenImageModel.QWEN_IMAGE_21_TURBO_7B_DWD,
            QwenImageModel.QWEN_IMAGE_21_VIGGLE_IMAGE_SWAP,
        )


class QwenImageTaskResponse(BaseModel):
    """Response for async task submission."""

    task_id: str = Field(..., description="Task ID for polling status")


class QwenImageRequest(BaseModel):
    """Request model for Qwen Image 2.1 text-to-image and editing."""

    model_config = {"protected_namespaces": ()}

    # Core parameters
    prompt: str = Field(..., description="Text prompt for image generation or editing")
    seed: int = Field(
        default=-1, description="Random seed for reproducibility (-1 for random)"
    )
    num_inference_steps: int = Field(
        default=8,
        ge=1,
        le=100,
        description="Number of inference steps (defaults vary by model: 40 base, 8 Turbo, 6 Viggle, 8 DWD)",
    )
    width: int = Field(
        default=1024, ge=256, le=4096, description="Image width in pixels"
    )
    height: int = Field(
        default=1024, ge=256, le=4096, description="Image height in pixels"
    )
    batch_size: int = Field(
        default=1, ge=1, le=16, description="Number of images to generate"
    )
    model: QwenImageModel = Field(
        default=QwenImageModel.QWEN_IMAGE_21_TURBO_7B,
        description="Model to use: qwen_image_21_7B (base), qwen_image_21_turbo_7B, qwen_image_21_turbo_7B_dwd (DWD), qwen_image_21_viggle_image_swap",
    )

    # Image prompt type
    image_prompt_type: str = Field(
        default="KI",
        description="Image prompt type: KI (first image is main subject/landscape), I (reference images are people/objects). Viggle models use KI.",
    )

    # Input image (for editing / reference-based generation)
    image_path: Optional[str] = Field(
        default=None,
        description="Path to input image for editing or as the main subject",
    )

    # LoRA parameters
    activated_loras: Optional[str] = Field(
        default=None,
        description="Comma-separated list of LoRA file paths or URLs",
    )

    # Guidance scale
    guidance_scale: Optional[float] = Field(
        default=None,
        description="Guidance scale (defaults to 1 for Turbo/DWD/Viggle, 4 for base)",
    )

    # KV Cache setting (qwen-specific)
    kv_cache: Optional[str] = Field(
        default=None,
        description="KV Cache mode: Disabled (lowest VRAM), INT8 (fastest), INT8_RAM (lowest VRAM, streams from RAM)",
    )

    # RGBA output
    rgba: Optional[bool] = Field(
        default=False,
        description="Enable RGBA output with transparent background. Only applies to base and Turbo variants.",
    )

    # Inpainting (optional — only for base and Turbo variants)
    mask_path: Optional[str] = Field(
        default=None, description="Path to mask image for inpainting"
    )
    inpaint_reference_path: Optional[str] = Field(
        default=None,
        description="Path to reference image for inpainting",
    )
    inpaint_preset: Optional[int] = Field(
        default=0,
        ge=0,
        le=5,
        description="Inpainting method: 0=Masked Denoising, 2=LanPaint 2 steps, 3=LanPaint 5 steps, 4=LanPaint 10 steps, 5=LanPaint 15 steps",
    )
    denoising_strength: Optional[float] = Field(
        default=1.0,
        ge=0.0,
        le=1.0,
        description="Denoising strength for masked editing",
    )

    # Control image (for outpainting / pose control)
    control_image_path: Optional[str] = Field(
        default=None,
        description="Path to control image for outpainting or pose guidance",
    )

    def to_wgp_settings(self) -> dict:
        """Convert to WanGP task settings dict."""

        settings = {
            # Core parameters
            "prompt": self.prompt,
            "seed": self.seed,
            "num_inference_steps": self.num_inference_steps,
            "resolution": f"{self.width}x{self.height}",
            "batch_size": self.batch_size,
            "model_type": self.model.model_type,
            "image_mode": 1,  # Default: text-to-image or reference editing
            "image_prompt_type": self.image_prompt_type,
            # Output - auto-generate uuid filename
            "output_filename": f"{uuid.uuid4()}.png",
            # LoRA settings
            "activated_loras": [],
            "loras_multipliers": ["1.0"],
        }

        # Viggle Image Swap: fixed settings
        if self.model == QwenImageModel.QWEN_IMAGE_21_VIGGLE_IMAGE_SWAP:
            settings["sample_solver"] = "viggle_v02"
            settings["guidance_scale"] = 1.0
            settings["video_prompt_type"] = "KI"
            settings["num_inference_steps"] = 6
            settings["resolution"] = "1024x1024"

            # Image is the picture to edit (image 1)
            if self.image_path:
                settings["image_refs"] = [self.image_path]

        else:
            # Set guidance scale
            gs = (
                self.guidance_scale
                if self.guidance_scale is not None
                else self.model.default_guidance_scale
            )
            settings["guidance_scale"] = gs

            # Set sample solver
            settings["sample_solver"] = self.model.default_sample_solver

            # DWD: locked to 8 steps, no CFG
            if self.model == QwenImageModel.QWEN_IMAGE_21_TURBO_7B_DWD:
                settings["num_inference_steps"] = 8
                settings["guidance_scale"] = 1.0
                settings["sample_solver"] = "qwen21_turbo"

            # Handle LoRAs
            if self.activated_loras:
                loras = [l.strip() for l in self.activated_loras.split(",") if l.strip()]
                settings["activated_loras"] = loras

            # Handle image input (editing / reference)
            if self.image_path:
                settings["image_refs"] = [self.image_path]

            # Handle inpainting (base and Turbo variants only)
            if self.mask_path and self.model.supports_inpainting:
                settings["image_mode"] = 2  # Inpainting mode
                settings["image_mask"] = [self.mask_path]
                settings["video_prompt_type"] = "VAG"
                settings["model_mode"] = self.inpaint_preset
                settings["denoising_strength"] = self.denoising_strength

                if self.inpaint_reference_path:
                    settings["image_guide"] = [self.inpaint_reference_path]

                # Control image for outpainting
                if self.control_image_path:
                    settings["image_guide"] = [self.control_image_path]

            # KV Cache
            if self.kv_cache:
                if settings.get("custom_settings") is None:
                    settings["custom_settings"] = {}
                settings["custom_settings"]["qwen21_kv_cache"] = self.kv_cache

            # RGBA
            if self.rgba and self.model.supports_rgba:
                if settings.get("custom_settings") is None:
                    settings["custom_settings"] = {}
                settings["custom_settings"]["rgba"] = "Enabled"

        return settings


class QwenImageResponse(BaseModel):
    """Response model for Qwen Image 2.1 generation."""

    model_config = {"protected_namespaces": ()}

    status: str = Field(..., description="Generation status: pending, success, failed")
    task_id: Optional[str] = Field(default=None, description="Task ID for tracking")
    images: Optional[list[str]] = Field(
        default=None, description="URLs to generated images (filled on completion)"
    )
    seed_used: Optional[int] = Field(
        default=None, description="Seed that was used for generation"
    )
    model_used: Optional[str] = Field(
        default=None, description="Model that was used for generation"
    )
    steps: Optional[int] = Field(
        default=None, description="Number of inference steps used"
    )
    resolution: Optional[str] = Field(default=None, description="Output resolution")
    batch_size: Optional[int] = Field(
        default=None, description="Number of images generated"
    )
    progress: Optional[int] = Field(
        default=None, description="Progress percentage (0-100)"
    )
    preview_image: Optional[str] = Field(
        default=None, description="Base64 encoded preview image (during generation)"
    )
    finished_image: Optional[str] = Field(
        default=None, description="URL to the finished image (on completion)"
    )
