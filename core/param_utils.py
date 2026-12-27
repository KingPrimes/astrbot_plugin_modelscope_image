"""纯参数处理函数：数值夹取、区间解析、尺寸归一化、比例解析、预设解析、参数回显。

不依赖 astrbot / aiohttp，可独立单元测试（见 tests/test_param_utils.py）。
"""

from __future__ import annotations

import json
from typing import Any

from .constants import ASPECT_MAP, RANGE_RE, SIZE_RE


def clamp_or_default(raw: Any, lo: float, hi: float, default: float) -> float:
    """把任意输入转成 [lo, hi] 内的数字；非法、空值、0、负数都返回 default。

    约定：0 和负数表示「调用方没指定」，交给默认值处理。
    """
    if raw is None or raw == "":
        return default
    try:
        v = float(raw)
    except (TypeError, ValueError):
        return default
    if v <= 0:
        return default
    return max(lo, min(hi, v))


def parse_range(
    raw: Any, default: tuple[float, float], integer: bool = False
) -> tuple[float, float]:
    """解析「最小值-最大值」格式的区间配置，解析失败则原样返回 default。"""
    m = RANGE_RE.match(str(raw or "").strip())
    if not m:
        return default
    caster = int if integer else float
    lo, hi = caster(m.group(1)), caster(m.group(2))
    return (lo, max(lo, hi))


def align_to_grid(value: int, lo: int, hi: int, grid: int = 8) -> int:
    """对齐到 grid 的倍数并夹在 [lo, hi] 内。SD/SDXL 对宽高有 8 倍数硬要求。"""
    value = max(lo, min(hi, int(value)))
    return max(lo, (value // grid) * grid)


def normalize_size(raw: Any, fallback: str, lo: int, hi: int) -> str:
    """把任意尺寸写法归一化成 宽x高（8 的倍数、夹在 [lo, hi] 内）。非法则用 fallback。"""
    m = SIZE_RE.match(str(raw or "").strip())
    if not m:
        return fallback
    w = align_to_grid(int(m.group(1)), lo, hi)
    h = align_to_grid(int(m.group(2)), lo, hi)
    return f"{w}x{h}"


def workbench_size_presets(default_size: str, lo: int, hi: int) -> list[dict[str, str]]:
    """只展示当前尺寸区间内无需后端修正的预设。"""
    ratios = ("4:5", "2:3", "9:16", "4:3", "3:2", "16:9", "2.35:1")
    candidates = [
        ("默认", default_size),
        ("方形", ASPECT_MAP["1:1"]),
        ("竖版人像", "832x1216"),
        ("横版", "1216x832"),
        *((ratio, ASPECT_MAP[ratio]) for ratio in ratios),
    ]
    if hi <= 1024:
        candidates.extend([
            ("4:3", "1024x768"), ("3:4", "768x1024"),
            ("16:9", "1024x576"), ("9:16", "576x1024"),
            ("方形", "768x768"), ("方形", "512x512"),
        ])
    presets: dict[str, dict[str, str]] = {}
    for label, size in candidates:
        if size and normalize_size(size, "", lo, hi) == size:
            presets.setdefault(size, {"label": label, "value": size})
    return list(presets.values())


def parse_aspect(raw: Any) -> str:
    """比例说法 → 具体尺寸。认不出来返回空串，调用方自己回退默认值。

    模型只需要说"横版""竖版""方形""16:9"，不用记 832x1216 这类数字。
    尺寸换算放在这里，能保证只用 SDXL 训练过的标准分辨率。
    """
    key = str(raw or "").strip().lower().replace("：", ":").replace(" ", "")
    if not key:
        return ""
    # 万一模型直接写了 宽x高，也认（兼容旧习惯和命令模式）
    if SIZE_RE.match(key):
        return key
    exact = ASPECT_MAP.get(key)
    if exact:
        return exact
    # 兜底："要个横版的""横版16:9" 这种带杂字的写法；
    # 跳过单字键，避免 "方" 之类在别的词里被误命中
    for token, size in ASPECT_MAP.items():
        if len(token) >= 2 and token in key:
            return size
    return ""


def parse_model_preset(raw: str) -> tuple[dict, str]:
    """解析「模型推荐参数」配置。

    支持两种写法：
      A) JSON：{"steps":28,"guidance":5.5,"size":"832x1216",
                "negative_prompt":"lowres, bad hands","notes":"guidance 4-7 之间最稳"}
         → 既能当兜底值，又把 notes 交给 LLM 参考
      B) 纯文本：整段作为给 LLM 的说明，兜底值用内置默认
         → 不想写 JSON 也不会出错

    返回 (兜底参数字典, 给 LLM 的说明文本)
    """
    raw = (raw or "").strip()
    if not raw:
        return {}, ""
    try:
        d = json.loads(raw)
        if isinstance(d, dict):
            notes = str(d.pop("notes", "") or "").strip()
            vals = {
                k: v
                for k, v in d.items()
                if k in ("steps", "guidance", "size", "negative_prompt")
            }
            return vals, notes or raw
    except Exception:
        pass
    return {}, raw


def format_params(used: dict) -> str:
    """把实际参数回显给用户，seed 可以直接拿来复现。"""
    if used.get("protocol", "modelscope") != "modelscope":
        fields = [str(used[key]) for key in ("provider", "model", "size") if used.get(key)]
        if used.get("quality"):
            fields.append(f"画质 {used['quality']}")
        return "｜".join(fields) + "\n"
    line = (
        f"{used['size']}｜{used['steps']} 步｜CFG {used['guidance']}"
        f"｜seed {used['seed']}"
    )
    if used.get("model"):
        line = f"{used['model']}｜{line}"
    if used.get("loras"):
        weights = used.get("lora_weights") or {}
        labels = [
            f"{mid}({weights[mid]:g})" if mid in weights else str(mid)
            for mid in used["loras"]
        ]
        line += f"｜LoRA {'+'.join(labels)}"
    return line + "\n"
