"""astrbot_plugin_modelscope_image 插件的全局常量：参数边界、正则、LoRA 规则、重试策略、比例映射表。

纯数据定义，不依赖 astrbot / aiohttp，任何模块都可以直接 import 而不产生循环依赖。
"""

from __future__ import annotations

import re

PLUGIN_NAME = "astrbot_plugin_modelscope_image"

# ------------------------------------------------------------------ 参数边界
# 以下是魔搭的通用默认区间，真实边界按模型不同；
# 经 size_range / guidance_range / steps_range 三个配置项按模型调整，
# 换模型后建议先用超范围值探一次真实边界。
SIZE_MIN, SIZE_MAX = 64, 2048          # SD 系列默认区间（FLUX/Qwen-Image 等上限更窄）
GUID_MIN, GUID_MAX = 1.0, 20.0         # 默认区间包含支持 CFG 1.0 的 Turbo 模型
STEP_MIN, STEP_MAX = 1, 50             # 官方文档写 1-100，WAI-illustrious 实测上限 50
DEFAULT_GUIDANCE = 1.0
DEFAULT_STEPS = 8
SEED_MAX = 2**31 - 1
PROMPT_MAX_LEN = 2000
NEGATIVE_PROMPT_MAX_LEN = 4000

# ModelScope Model-Id 格式：作者/名称（绘图主模型、LoRA 共用同一套校验规则）
MODEL_ID_RE = re.compile(r"^[^/\s]+/[^/\s]+$")
SIZE_RE = re.compile(r"^\s*(\d{2,4})\s*[xX*×]\s*(\d{2,4})\s*$")
RANGE_RE = re.compile(r"^\s*([\d.]+)\s*[-~]\s*([\d.]+)\s*$")

# ------------------------------------------------------------------ LoRA 白名单
# ModelScope 的 loras 字段：字符串表示单个 LoRA（权重按 1.0），字典 {Model-Id: 权重} 可传单个或
# 多个 LoRA 的权重。官方约束：多 LoRA 权重总和须为 1.0、最多 6 个；单个 LoRA 权重不应超过 1.0。
# 权重过低（低于 0.4）会导致 LoRA 完全不生效，因此插件层把可设置范围统一夹取到 0.4~1.0，
# 并在发送多个 LoRA 前按比例归一化到总和 1.0。
# 官方接口上限 6 个；插件层收紧为单次最多 3 个，每个模型白名单最多 10 条（存 plugin_data）。
LORA_MAX_PER_CALL = 3
LORA_MAX_ENTRIES = 10
LORA_DEFAULT_WEIGHT = 1.0
LORA_MIN_WEIGHT = 0.4
LORA_MAX_WEIGHT = 1.0

# ------------------------------------------------------------------ 失败重试
# 魔搭出图任务失败（task_status=FAILED）多半是服务端临时故障，换一次种子重试常能过。
# 只重试「靠重试有机会好」的错误：任务失败、5xx/429、连接抖动。
# 参数错误（4xx）是确定性的，超时则预算已花完，两者都不重试。
GENERATE_MAX_ATTEMPTS = 2
RETRY_MIN_REMAINING = 20.0  # 剩余预算低于这个秒数就放弃重试，避免撞上 tool_call_timeout
RETRY_DELAY = 1.5  # 重试前歇一下，给服务端缓口气

# 页面展示及 LLM 画面回传共用的图片大小上限（正常出图 1~3MB）
MAX_IMAGE_BYTES = 20 * 1024 * 1024
MAX_REFERENCE_IMAGES = 4
MAX_IMAGES_PER_CALL = 10
DEFAULT_IMAGES_PER_CALL_LIMIT = 2

# 比例 → 具体尺寸。
# 全部取 Krea 2 官方支持的 8 档分辨率（krea.ai/docs），出图质量最稳——
# 随手算个 "900x1600" 这种非训练档位，容易崩构图。让模型只说比例，换算交给这里。
# 官方档位：1:1=1024x1024, 4:3=1184x896, 3:2=1248x832, 16:9=1376x768,
#           2.35:1=1568x672, 4:5=928x1152, 2:3=832x1248, 9:16=768x1376
ASPECT_MAP: dict[str, str] = {
    # 中文口语（精确匹配优先）
    "竖版": "832x1248",
    "竖图": "832x1248",
    "竖向": "832x1248",
    "人物": "928x1152",
    "横版": "1248x832",
    "横图": "1248x832",
    "横向": "1248x832",
    "风景": "1248x832",
    "方形": "1024x1024",
    "正方": "1024x1024",
    "方图": "1024x1024",
    "头像": "1024x1024",
    "超宽": "1568x672",
    "电影": "1568x672",
    # 英文（提示词多是英文，模型容易顺手写这个）
    "portrait": "832x1248",
    "vertical": "832x1248",
    "landscape": "1248x832",
    "horizontal": "1248x832",
    "square": "1024x1024",
    "cinematic": "1568x672",
    # 比例写法（官方 8 档；3:4/5:4 无官方档，就近映射 4:5）
    "1:1": "1024x1024",
    "4:5": "928x1152",
    "5:4": "1152x896",
    "2:3": "832x1248",
    "3:4": "928x1152",
    "9:16": "768x1376",
    "4:3": "1184x896",
    "3:2": "1248x832",
    "16:9": "1376x768",
    "2.35:1": "1568x672",
    "1:2": "768x1376",
    "2:1": "1376x768",
    # 单字放最后，只在精确匹配时命中，避免被别处子串误吸
    "竖": "832x1248",
    "横": "1248x832",
    "方": "1024x1024",
}
