"""稳定的绘图工具定义，供 AstrBot 随 LLM 请求发送。"""

from __future__ import annotations

from .constants import NEGATIVE_PROMPT_MAX_LEN
from .providers import IMAGIFLY_QUALITIES, IMAGIFLY_STEPS, IMAGIFLY_TIERS

IMAGE_TOOL_NAME = "llm_modelscope_generate_image"
API_IMAGE_TOOL_NAME = "llm_api_generate_image"

_COUNT = {
    "type": "integer",
    "minimum": 1,
    "default": 1,
    "description": "Number of images to generate from the same prompt. The plugin enforces the configured per-call limit.",
}
_ASPECT = {
    "type": "string",
    "description": "Image width-to-height ratio such as 1:1, 2:3, or 16:9. Omit to use the configured default.",
}


def build_api_tool_schema(protocol: str = "") -> tuple[str, dict]:
    imagifly = protocol == "imagifly"
    extra = {}
    if imagifly:
        extra = {
            "resolution_tier": {
                "type": "string", "enum": list(IMAGIFLY_TIERS),
                "description": "Resolution tier for supported Imagifly models. Omit to use the configured default.",
            },
            "steps": {
                "anyOf": [
                    {"type": "integer", "minimum": 1},
                    {"type": "string", "enum": list(IMAGIFLY_STEPS)},
                ],
                "description": "Inference steps or a preset for supported models. Omit to use the configured default.",
            },
            "negative_prompt": {
                "type": "string", "maxLength": NEGATIVE_PROMPT_MAX_LEN,
                "description": "Things to avoid in the image. Omit to use the configured default.",
            },
        }
    return (
        "Generate or edit images with the configured image API. Use operation=reference for new images based on a reference "
        "or operation=edit when the user asks to change an existing image. "
        "AstrBot runs the job in the background and may use a configured backup on failure. "
        "The plugin delivers the generated image directly to the user. Never call send_message_to_user or any other sending tool to resend it.",
        {
            "type": "object",
            "properties": {
                "prompt": {"type": "string", "minLength": 1, "description": "Describe the scene to draw."},
                "aspect": _ASPECT,
                "quality": {
                    "type": "string", "enum": list(IMAGIFLY_QUALITIES) if imagifly else ["auto", "low", "medium", "high"],
                    "description": "Image rendering quality on supported APIs. Omit to use the configured default.",
                },
                **extra,
                "count": _COUNT,
                "operation": {
                    "type": "string", "enum": ["generate", "reference", "edit"], "default": "generate",
                    "description": "Generate from text, generate using references, or edit existing images.",
                },
                "reference_source": {
                    "type": "string", "enum": ["auto", "current", "reply", "latest"], "default": "auto",
                    "description": "For references or edits, auto uses attachments from the current message or quoted reply, "
                                   "then the last image generated for this user in this conversation. "
                                   "Use current, reply, or latest when the user identifies a specific source.",
                },
            },
            "required": ["prompt"],
            "additionalProperties": False,
        },
    )


def build_image_tool_schema() -> tuple[str, dict]:
    return (
        "Generate images with ModelScope from a textual scene description. "
        "AstrBot runs the job in the background and may use a configured backup on failure. "
        "Use the configured defaults unless the user asks for specific settings. "
        "To look up current tuning options or allowed LoRA aliases, call with options_only=true and an empty prompt. "
        "The plugin delivers the generated image directly to the user. Never call send_message_to_user or any other sending tool to resend it.",
        {
            "type": "object",
            "properties": {
                "prompt": {"type": "string", "description": "Describe the subject, scene, style and lighting."},
                "aspect": _ASPECT,
                "steps": {"type": "integer", "description": "Sampling steps. Omit to use the configured default."},
                "guidance": {"type": "number", "description": "Guidance scale. Omit to use the configured default."},
                "seed": {"type": "integer", "description": "Seed from 0 to 2147483647. Omit or pass -1 to randomize."},
                "negative_prompt": {"type": "string", "description": "Things to avoid in the generated image."},
                "lora_names": {
                    "type": "string",
                    "description": "Up to three comma-separated LoRA aliases from the configured whitelist.",
                },
                "options_only": {
                    "type": "boolean",
                    "description": "Return current ModelScope settings and LoRA aliases without generating an image.",
                },
                "count": _COUNT,
            },
            "required": ["prompt"],
            "additionalProperties": False,
        },
    )
