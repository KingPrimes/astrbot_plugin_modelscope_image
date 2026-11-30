"""读取、保存和筛选 LoRA 白名单。"""

from __future__ import annotations

import contextlib
import json
from pathlib import Path

from astrbot.api import logger

from .constants import LORA_MAX_PER_CALL, LORA_MIN_WEIGHT, LORA_WEIGHT_SUM, PLUGIN_NAME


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


def usable_loras(entries: list[dict], model: str) -> list[dict]:
    """当前绘图模型可用的白名单条目（enabled 且 base_model 匹配）。"""
    return [
        e
        for e in entries
        if e.get("enabled", True) and str(e.get("base_model", "")) == model
    ]


def select_loras(
    requested: list[str],
    entries: list[dict],
    base_model: str,
) -> tuple[dict[str, float], list[str]]:
    """按白名单筛选 LLM 请求的 LoRA 并组装权重。

    Args:
        requested: LLM 传入的名称列表（alias 或 model_id，已拆分）。
        entries: 白名单全量条目（未过滤）。
        base_model: 当前绘图模型 ID，仅匹配 base_model 相同且 enabled 的条目。

    Returns:
        (loras_dict, skipped)：loras_dict 为空表示不使用 LoRA；
        skipped 是被丢弃的名称（不在白名单/重复/超量），供日志与回显。
        loras_dict 长度恒 <= LORA_MAX_PER_CALL，调用方无需再次校验。
    """
    if not requested:
        return {}, []

    table: dict[str, dict] = {}
    for e in entries:
        if not e.get("enabled", True):
            continue
        if str(e.get("base_model", "")) != base_model:
            continue
        alias = str(e.get("alias", ""))
        mid = str(e.get("model_id", ""))
        table[alias] = e
        table[mid] = e
        # 大小写宽容：LLM 输出的 Model-Id 大小写容易漂移
        table[alias.lower()] = e
        table[mid.lower()] = e

    picked: list[dict] = []
    skipped: list[str] = []
    seen: set[str] = set()
    for name in requested:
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

    if len(picked) == 1:
        return {picked[0]["model_id"]: LORA_WEIGHT_SUM}, skipped

    weights = [
        max(LORA_MIN_WEIGHT, float(e.get("default_weight") or LORA_WEIGHT_SUM))
        for e in picked
    ]
    total = sum(weights)
    # weights 由 picked 一一推导而来，长度恒相等；strict=True 让这个前提显式可验证
    loras = {
        e["model_id"]: round(w / total, 4) for e, w in zip(picked, weights, strict=True)
    }
    # 归一化的舍入误差补到第一项上，保证和恰为 1.0
    diff = round(LORA_WEIGHT_SUM - sum(loras.values()), 4)
    if diff:
        first = next(iter(loras))
        loras[first] = round(loras[first] + diff, 4)
    return loras, skipped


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
    for e in entries:
        if not e.get("enabled", True):
            continue
        if str(e.get("base_model", "")) != base_model:
            continue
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
