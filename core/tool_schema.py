"""把模型推荐参数注入到 AstrBot LLM 工具（draw）描述里的逻辑。

原理：AstrBot 的 @filter.llm_tool 在**类定义时**就解析 docstring 生成 JSON Schema
并注册了（star_handler.py: func_doc = awaitable.__doc__），之后在 __init__ 里改
docstring 不再生效。

但 FuncCallManager.get_full_tool_set() 每次都从 func_list 里的对象重新读取
description 来构造 _PermissionGuardedTool，parameters 更是同一个 dict 引用，
所以直接改 func_list 里那个对象就能生效。

这是依赖 AstrBot 内部结构的做法，patch_draw_tool 内部用 try/except 兜住：
失败只降级（LLM 按 docstring 的通用描述调用），不影响出图。
"""

from __future__ import annotations

from . import logger


def find_draw_tool(manager):
    """从 FunctionToolManager 里取出 draw 工具对象。

    不同 AstrBot 版本的方法名不一致（4.29 是 get_func），这里按顺序兜底，
    最后退化到直接遍历 func_list。
    """
    for attr in ("get_func", "get_tool"):
        fn = getattr(manager, attr, None)
        if callable(fn):
            try:
                tool = fn("draw")
                if tool is not None:
                    return tool
            except Exception:
                pass
    for f in getattr(manager, "func_list", None) or []:
        if getattr(f, "name", None) == "draw":
            return f
    return None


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
        "Image generation runs in the background: this call returns "
        '"submitted" immediately instead of the final result — that is NOT '
        "a failure. The image is sent to the user automatically once ready; "
        "do not wait for it and do not call this tool again for the same "
        "request. You can tell the user it is being generated and end your "
        "turn now.",
        "",
        "Pick the aspect ratio based on the content, not a fixed default — "
        "a wrong composition ruins an otherwise good image:",
        "- portrait → single character portrait, full body or half body, "
        "vertical subject",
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
        f"Current defaults: size {p_size} | steps {p_steps} | "
        f"guidance {p_guidance}",
        "",
        "Limitation: the sampler/scheduler is fixed server-side by "
        "ModelScope — the API has no such parameter and it cannot be "
        "adjusted. If the user asks, say so honestly instead of making "
        "something up.",
    ]
    return "\n".join(lines)


def patch_draw_tool(plugin, usable_loras: list[dict]) -> None:
    """把 plugin 当前的模型推荐参数写进 draw 工具的描述里。失败只降级不报错。"""
    try:
        from astrbot.core.provider.register import llm_tools

        tool = find_draw_tool(llm_tools)
        if tool is None:
            logger.warning("未找到 draw 工具，跳过推荐参数注入")
            return

        tool.description = build_tool_description(
            plugin.model, plugin.preset_notes, plugin.p_size,
            plugin.p_steps, plugin.p_guidance,
        )
        params = getattr(tool, "parameters", None)
        if isinstance(params, dict):
            # 框架不生成 required，模型会以为 prompt 也可以不传
            params["type"] = "object"
            params["required"] = ["prompt"]
        props = (params or {}).get("properties", {})

        if "aspect" in props:
            props["aspect"]["description"] = (
                "Aspect ratio, chosen by content — give only the ratio, not "
                "pixel dimensions (pixels are derived automatically): "
                "portrait=single character portrait/full body/half body; "
                "landscape=scenery/indoor-outdoor scene/multiple subjects "
                "side by side/horizontal action; square=avatar/icon/"
                "close-up/simple centered subject; ultrawide=cinematic "
                "panorama. Options: 1:1, 4:5, 2:3, 9:16 (portrait), 4:3, "
                "3:2, 16:9, 2.35:1 (landscape). Leave empty to use the "
                "recommended ratio."
            )
        if "steps" in props:
            props["steps"]["description"] = (
                f"Sampling steps, range {plugin.step_min}-{plugin.step_max}. "
                "Increase for more detail or complex scenes, decrease for "
                f"simple ones. Pass 0 to use the recommended value "
                f"({plugin.p_steps})."
            )
        if "guidance" in props:
            props["guidance"]["description"] = (
                f"Prompt guidance scale (CFG). Fixed at {plugin.p_guidance} "
                f"for the current model — pass {plugin.p_guidance} or leave "
                "it empty; do not use any other value."
            )
        if "seed" in props:
            props["seed"]["description"] = (
                "Random seed, 0 to 2147483647. Reuse the seed echoed back "
                "from a previous result to reproduce the same image. Pass "
                "-1 for a new random seed every time."
            )
        if "negative_prompt" in props:
            props["negative_prompt"]["description"] = (
                "Negative prompt — things that should NOT appear in the "
                "image. Leave empty to use the default negative prompt."
            )

        # 缓存原始 LoRA 参数定义，便于白名单从空恢复时重新显示该参数。
        lora_schema = getattr(tool, "_modelscope_image_lora_schema", None)
        if lora_schema is None and "lora_names" in props:
            lora_schema = props["lora_names"]
            tool._modelscope_image_lora_schema = lora_schema

        if lora_schema is not None:
            if usable_loras:
                # alias / note 是用户在白名单页面自己填的数据（可能是中文），
                # 原样透传，不翻译——LLM 必须原样把 alias 传回来才能匹配上。
                lines = [
                    f"- {e.get('alias', '')}: {e.get('note') or 'no notes'} "
                    f"(default weight {e.get('default_weight', 1.0)})"
                    for e in usable_loras
                ]
                lora_schema["description"] = (
                    "Available LoRA styles (comma-separated names, up to 3, "
                    "can be combined). Only use one when it matches the "
                    "requested style — pass none if nothing matches. "
                    "Available list:\n" + "\n".join(lines)
                )
                props["lora_names"] = lora_schema
            else:
                props.pop("lora_names", None)

        logger.info(
            "已把模型推荐参数写入 draw 工具描述（%s 字符）",
            len(tool.description),
        )
        logger.info("  ≥ %s", tool.description.replace("\n", " ")[:160])
        for key in ("aspect", "size", "steps", "guidance", "seed", "negative_prompt"):
            if key in props:
                logger.info(
                    "  · %s: %s",
                    key,
                    str(props[key].get("description", ""))[:70],
                )
    except Exception as e:  # noqa: BLE001 - 绝不因内部结构变动阻断插件
        logger.warning("注入工具描述失败（不影响出图）：%s", e)
