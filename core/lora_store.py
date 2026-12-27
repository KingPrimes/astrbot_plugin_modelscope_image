"""读取、保存和筛选 LoRA 白名单。"""

from __future__ import annotations

import contextlib
import json
import math
from pathlib import Path
from typing import Any

from astrbot.api import logger

from .constants import (
    LORA_DEFAULT_WEIGHT,
    LORA_MAX_PER_CALL,
    LORA_MAX_WEIGHT,
    LORA_MIN_WEIGHT,
    PLUGIN_NAME,
)


def lora_store_path(data_dir: Path | str) -> Path:
    return Path(data_dir) / "plugin_data" / PLUGIN_NAME / "loras.json"


def load_lora_store(path: Path) -> dict:
    """读白名单；文件缺失视为空白名单，损坏则备份旧文件并视为空。"""
    try:
        with open(path, encoding="utf-8-sig") as f:
            data = json.load(f)
        if isinstance(data, dict) and isinstance(data.get("entries"), list):
            return data
        logger.warning("loras.json 结构异常，按空白名单处理")
    except FileNotFoundError:
        pass
    except Exception as exc:
        logger.warning("loras.json 读取失败，按空白名单处理：%s", exc)
        with contextlib.suppress(OSError):
            path.replace(path.with_suffix(".json.bak"))
    return {"version": 1, "entries": []}


def save_lora_store(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    tmp.replace(path)


def model_loras(entries: list[dict], model: str) -> list[dict]:
    """管理页需要显示本模型的全部条目，包括已停用的条目。"""
    return [e for e in entries if isinstance(e, dict) and e.get("base_model") == model]


def usable_loras(entries: list[dict], model: str) -> list[dict]:
    """只向绘图工具提供当前模型可用的条目。"""
    return [
        e
        for e in model_loras(entries, model)
        if e.get("enabled", True) and e.get("alias") and e.get("model_id")
    ]


def clamp_lora_weight(value: Any, default: float = LORA_DEFAULT_WEIGHT) -> float:
    """把权重转成有限浮点数并夹取到 0.4~1.0；空值、布尔或非数字返回 default。

    低于 0.4 的权重可能让 LoRA 完全不生效，统一提升到 0.4；高于 1.0 按 1.0 处理。
    """
    if value is None or isinstance(value, bool) or (isinstance(value, str) and not value.strip()):
        return default
    try:
        weight = float(value)
    except (TypeError, ValueError):
        return default
    if not math.isfinite(weight):
        return default
    return round(max(LORA_MIN_WEIGHT, min(LORA_MAX_WEIGHT, weight)), 4)


def normalize_lora_weights(weights: dict[str, float]) -> dict[str, float]:
    """按魔搭接口约束处理请求权重：单个 LoRA 保留自身权重，多个 LoRA 按比例归一化到和为 1.0。

    每个输入权重先夹取到 0.4~1.0；多 LoRA 归一化保留相对比例，最后一项补齐四舍五入误差，
    确保字典值之和严格等于 1.0。
    """
    items = [
        (str(model_id), clamp_lora_weight(weight))
        for model_id, weight in (weights or {}).items()
    ]
    if len(items) <= 1:
        return dict(items)
    total = sum(weight for _, weight in items)
    if total <= 0:
        return dict(items)
    normalized: dict[str, float] = {}
    remaining = 1.0
    for index, (model_id, weight) in enumerate(items):
        if index == len(items) - 1:
            share = round(remaining, 4)
        else:
            share = round(weight / total, 4)
            remaining -= share
        normalized[model_id] = share
    return normalized


def entry_default_weight(entry: dict) -> float:
    """白名单条目配置的默认权重；缺失或 0 视为 1.0。"""
    return clamp_lora_weight(entry.get("default_weight") or LORA_DEFAULT_WEIGHT)


def parse_lora_weight_overrides(raw: Any) -> tuple[dict[str, float], list[str]]:
    """解析单次 LoRA 权重覆盖，返回 (weights, invalid_names)。

    兼容 LLM 工具标准格式 [{"name": ..., "weight": ...}]，同时宽容处理
    {name: weight} 字典、JSON 字符串以及「水彩:0.8,胶片:0.6」文本。
    名称是否属于白名单由 select_loras / classify_lora_request 校验；
    权重不是有限数字时记入 invalid_names，数值越界（含低于 0.4）则夹取到 0.4~1.0。
    """
    if raw is None or raw == "":
        return {}, []
    if isinstance(raw, str):
        text = raw.strip()
        if not text:
            return {}, []
        if text[0] in "[{":
            try:
                parsed = json.loads(text)
            except ValueError:
                return {}, [text]
            return parse_lora_weight_overrides(parsed)
        pairs_from_text: dict[str, Any] = {}
        invalid_parts: list[str] = []
        for part in text.replace("，", ",").split(","):
            part = part.strip()
            if not part:
                continue
            key, sep, value = part.partition(":")
            if not sep:
                key, sep, value = part.partition("：")
            if not sep or not key.strip():
                invalid_parts.append(part)
            else:
                pairs_from_text[key.strip()] = value.strip()
        parsed_weights, invalid_names = parse_lora_weight_overrides(pairs_from_text)
        return parsed_weights, invalid_parts + invalid_names

    pairs: dict[str, Any] = {}
    structural_invalid: list[str] = []
    if isinstance(raw, dict):
        source = [(key, value) for key, value in raw.items()]
    elif isinstance(raw, (list, tuple)):
        source = []
        for item in raw:
            if not isinstance(item, dict):
                structural_invalid.append(str(item))
                continue
            name = item.get("name") or item.get("alias") or item.get("model_id")
            source.append((name, item.get("weight")))
    else:
        return {}, [str(raw)]

    for key, value in source:
        name = str(key or "").strip()
        if not name:
            structural_invalid.append(str(key))
        else:
            pairs[name] = value

    weights: dict[str, float] = {}
    invalid: list[str] = list(structural_invalid)
    for name, value in pairs.items():
        if value is None or isinstance(value, bool):
            invalid.append(name)
            continue
        try:
            number = float(value)
        except (TypeError, ValueError):
            invalid.append(name)
            continue
        if not math.isfinite(number):
            invalid.append(name)
            continue
        weights[name] = clamp_lora_weight(number)
    return weights, invalid


def select_loras(
    requested: list[str],
    entries: list[dict],
    base_model: str,
    weight_overrides: dict[str, float] | None = None,
) -> tuple[dict[str, float], list[str]]:
    """按白名单筛选 LoRA 并确定每个 LoRA 的实际权重。

    Args:
        requested: 请求的名称列表（alias 或 model_id，已拆分）。
        entries: 白名单全量条目（未过滤）。
        base_model: 当前绘图模型 ID，仅匹配 base_model 相同且 enabled 的条目。
        weight_overrides: 本次调用指定的权重覆盖（key 为 alias 或 model_id）。
            出现在 weight_overrides 中但未写进 requested 的合法名称也会被选用；
            未写进 weight_overrides 的已选条目使用白名单 default_weight。
            每个权重夹取到 0.4~1.0；多个 LoRA 按比例归一化到总和 1.0，单个 LoRA 保留自身权重。

    Returns:
        (loras_dict, skipped)：loras_dict 为空表示不使用 LoRA；
        skipped 是被丢弃的名称（不在白名单/重复/超量），供日志与回显。
        loras_dict 长度恒 <= LORA_MAX_PER_CALL，调用方无需再次校验。
    """
    overrides = dict(weight_overrides or {})
    if not requested and not overrides:
        return {}, []

    table: dict[str, dict] = {}
    for e in usable_loras(entries, base_model):
        alias = str(e.get("alias", ""))
        mid = str(e.get("model_id", ""))
        table[alias] = e
        table[mid] = e
        # 大小写宽容：LLM 输出的 Model-Id 大小写容易漂移
        table[alias.lower()] = e
        table[mid.lower()] = e

    override_by_id: dict[str, float] = {}
    for raw_name, weight in overrides.items():
        key = str(raw_name or "").strip()
        entry = (table.get(key) or table.get(key.lower())) if key else None
        if entry is not None:
            override_by_id[entry["model_id"]] = clamp_lora_weight(weight)

    # 只把「尚未在 requested 里出现的」覆盖项名称并入请求列表：
    # 同名 LoRA 用短名写进 lora_names、用 Model-Id 写进 lora_weights 时不算重复丢弃。
    requested_ids = {
        entry["model_id"]
        for name in (requested or [])
        if (entry := table.get(str(name).strip()) or table.get(str(name).strip().lower())) is not None
    }
    extra_requested = [
        key
        for raw_key in overrides
        if (key := str(raw_key or "").strip())
        and (
            (entry := table.get(key) or table.get(key.lower())) is None
            or entry["model_id"] not in requested_ids
        )
    ]
    all_requested = [*(requested or []), *extra_requested]
    picked: list[dict] = []
    skipped: list[str] = []
    seen: set[str] = set()
    for name in all_requested:
        name = str(name).strip()
        if not name or name.lower() in seen:
            continue
        seen.add(name.lower())
        entry = table.get(name) or table.get(name.lower())
        if entry is None or any(p["model_id"] == entry["model_id"] for p in picked):
            skipped.append(name)
            continue
        picked.append(entry)

    if not picked:
        return {}, skipped
    if len(picked) > LORA_MAX_PER_CALL:
        skipped.extend(e["model_id"] for e in picked[LORA_MAX_PER_CALL:])
        picked = picked[:LORA_MAX_PER_CALL]

    loras = {
        e["model_id"]: override_by_id.get(e["model_id"], entry_default_weight(e))
        for e in picked
    }
    return normalize_lora_weights(loras), skipped


def classify_lora_request(
    requested: list[str],
    entries: list[dict],
    base_model: str,
) -> tuple[list[str], list[str], list[str]]:
    """按白名单给 LLM 请求的 LoRA 名称分类，专供「精确回告调用方」场景使用。

    和 select_loras() 共用同一套匹配规则（按 alias / model_id 大小写不敏感
    匹配，过滤 disabled / base_model 不符的条目），但不计算最终权重，而是把
    结果拆成三类，而不是 select_loras() 那种"能用的 + 一锅端的 skipped"：
    不然像"这个名字其实合法，只是单次最多 3 个超限了"这种情况会被误报成
    "不存在"，调用方（比如 LLM）可能会错误地以为自己传错了名字，换一个根本
    不存在的名字再试一次，陷入死循环。

    这里特意不复用 select_loras()：它的"重复引用同一个已选中条目"（比如
    alias 和 model_id 都传了同一个 LoRA）会被计进 skipped，这对"回显日志"
    来说无所谓，但对"要不要告诉调用方出错了"来说是误报——那个 LoRA 其实真
    的会被用到。两个函数服务的场景不同，分开实现更不容易踩坑；select_loras()
    自己的行为和测试保持不变。

    Returns:
        (accepted, not_found, overflow)
        accepted：会被实际使用的条目（已按 LORA_MAX_PER_CALL 截断），用
            model_id 表示
        not_found：请求里确实不在白名单（不存在/被禁用/绑定了别的
            base_model）的原始名称——这些才是真的要让调用方换名字重试的
        overflow：命中白名单的合法条目，但因为单次最多 LORA_MAX_PER_CALL
            个、排不下而被挤掉的条目，用 model_id 表示——这些名字本身没错，
            只是数量超了，不该被当成"不存在"回报
    """
    if not requested:
        return [], [], []

    table: dict[str, dict] = {}
    for e in usable_loras(entries, base_model):
        alias = str(e.get("alias", ""))
        mid = str(e.get("model_id", ""))
        table[alias] = e
        table[mid] = e
        table[alias.lower()] = e
        table[mid.lower()] = e

    picked: list[dict] = []
    not_found: list[str] = []
    seen: set[str] = set()
    for name in requested:
        name = str(name).strip()
        if not name or name.lower() in seen:
            continue
        seen.add(name.lower())
        entry = table.get(name) or table.get(name.lower())
        if entry is None:
            not_found.append(name)
            continue
        if any(p["model_id"] == entry["model_id"] for p in picked):
            # 重复引用同一个已选中的条目（alias 和 model_id 都传了之类）：
            # 这个 LoRA 本身合法、也确实会被用到，不是错误，直接忽略不报
            continue
        picked.append(entry)

    accepted, overflow = picked[:LORA_MAX_PER_CALL], picked[LORA_MAX_PER_CALL:]
    return (
        [e["model_id"] for e in accepted],
        not_found,
        [e["model_id"] for e in overflow],
    )
