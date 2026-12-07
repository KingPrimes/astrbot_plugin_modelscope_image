"""构建插件自己持有的 LLM 工具描述及 JSON Schema。"""

from __future__ import annotations

from .providers import LEGACY_PROVIDER

IMAGE_TOOL_NAME = "llm_modelscope_generate_image"


def build_tool_description(
    model: str, preset_notes: str, p_size: str, p_steps: int, p_guidance: float
) -> str:
    """生成给 LLM 看的工具描述（英文），内含当前模型的推荐参数。"""
    lines = [
        "Call the ModelScope text-to-image model to generate an image for "
        "the user based on their request.",
        "The `prompt` (scene description) is required; include subject, "
        "scene, style, and lighting.",
        "",
        "AstrBot runs this tool in the background and returns a task identifier immediately. "
        "When generation ends, the framework provides the image URL and visual content "
        "for review if available, or a failure result. "
        "Send the resulting image to the user; do not claim success before it finishes. "
        "Wait for a new user request before generating the same image again.",
        "",
        "Pick the aspect ratio based on the content, not a fixed default — "
        "a wrong composition ruins an otherwise good image:",
        "- portrait → single character portrait, full body or half body, vertical subject",
        "- landscape → scenery, indoor/outdoor scenes, two or more subjects "
        "side by side, horizontal action",
        "- square → avatar, icon, close-up, a simple centered subject",
        "You can also write a ratio directly: 9:16, 16:9, 3:4, 4:3, 1:1.",
        "Do not compute pixel dimensions yourself — just give the ratio, the "
        "plugin converts it to the right resolution.",
        "",
        "Other than aspect ratio, leave steps / guidance / seed / "
        "negative_prompt unset to use the recommended defaults — do not "
        "change them unless the user explicitly asks for it.",
        "",
        f"Current image model: {model}",
    ]
    if preset_notes:
        lines += ["", "Model-specific tuning notes:", preset_notes]
    lines += [
        "",
        f"Current defaults: size {p_size} | steps {p_steps} | guidance {p_guidance}",
        "",
        "Limitation: the sampler/scheduler is fixed server-side by "
        "ModelScope — the API has no such parameter and it cannot be "
        "adjusted. If the user asks, say so honestly instead of making "
        "something up.",
    ]
    return "\n".join(lines)


def build_image_tool_schema(plugin, usable_loras: list[dict]) -> tuple[str, dict]:
    """每次重建参数，避免修改全局工具注册表或缓存框架私有字段。"""
    properties = {
        "prompt": {
            "type": "string",
            "minLength": 1,
            "description": "Required scene description: subject, scene, style and lighting; preferably English.",
        },
        "aspect": {
            "type": "string",
            "description": (
                "Choose by content: portrait for a vertical character; landscape for scenery or "
                "multiple subjects; square for an avatar or close-up; ultrawide for a panorama. "
                "Or give a ratio such as 9:16, 16:9, 3:4, 4:3, 1:1. "
                "Do not calculate pixels. Leave empty to use the recommended ratio."
            ),
        },
        "steps": {
            "type": "integer",
            "description": (
                f"Sampling steps, range {plugin.step_min}-{plugin.step_max}. "
                f"Leave unset or pass 0 for the recommended value ({plugin.p_steps})."
            ),
        },
        "guidance": {
            "type": "number",
            "description": (
                f"Prompt guidance scale, range {plugin.guid_min}-{plugin.guid_max}. "
                f"Leave unset or pass 0 for the recommended value ({plugin.p_guidance})."
            ),
        },
        "seed": {
            "type": "integer",
            "description": "Seed, 0 to 2147483647. Leave unset or pass -1 for a new random seed.",
        },
        "negative_prompt": {
            "type": "string",
            "description": "Things to avoid in the image. Leave empty to use the configured default.",
        },
    }
    if usable_loras:
        styles = [
            f"- {entry.get('alias', '')}: {entry.get('note') or 'no notes'} "
            f"(default weight {entry.get('default_weight', 1.0)})"
            for entry in usable_loras
        ]
        properties["lora_names"] = {
            "type": "string",
            "description": (
                "Available LoRA style names, comma-separated, up to 3. Use only when matching "
                "the requested style. Leave empty to use no LoRA. Available list:\n"
                + "\n".join(styles)
            ),
        }
    active = plugin.active_provider
    if active.protocol == LEGACY_PROVIDER:
        description = build_tool_description(
            plugin.model, plugin.preset_notes, plugin.p_size, plugin.p_steps, plugin.p_guidance
        )
    else:
        fields = ["prompt"] if active.protocol == "chat_completions" else ["prompt", "aspect"]
        properties = {key: properties[key] for key in fields}
        description = (
            f"Generate an image with {active.model} from a textual scene description. "
            "AstrBot runs the tool in the background. An available backup interface may "
            "handle the request. Check the completion result for delivery status."
        )
    return description, {
        "type": "object",
        "properties": properties,
        "required": ["prompt"],
        "additionalProperties": False,
    }
