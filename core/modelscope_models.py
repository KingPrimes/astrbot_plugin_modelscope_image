"""魔搭模型配置。默认模型沿用旧配置字段，其余模型只保存自己的参数。"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass

from .constants import (
    DEFAULT_GUIDANCE,
    DEFAULT_STEPS,
    GUID_MAX,
    GUID_MIN,
    MODEL_ID_RE,
    RANGE_RE,
    SIZE_MAX,
    SIZE_MIN,
    SIZE_RE,
    STEP_MAX,
    STEP_MIN,
)
from .param_utils import (
    clamp_or_default,
    normalize_size,
    parse_model_preset,
    parse_range,
    workbench_size_presets,
)

MODEL_FIELDS = (
    "model", "model_note", "size", "steps_range", "size_range", "guidance_range",
    "model_preset", "default_negative_prompt",
)


@dataclass(frozen=True, slots=True)
class ModelSettings:
    model: str
    note: str
    step_min: int
    step_max: int
    size_min: int
    size_max: int
    guid_min: float
    guid_max: float
    default_size: str
    size: str
    steps: int
    guidance: float
    negative: str
    preset_notes: str

    def workbench_settings(self) -> dict:
        return {
            "model": self.model, "default_size": self.default_size,
            "preset_size": self.size, "preset_steps": self.steps,
            "preset_guidance": self.guidance, "negative_prompt": self.negative,
            "negative_len": len(self.negative),
            "step_range": [self.step_min, self.step_max],
            "size_range": [self.size_min, self.size_max],
            "guidance_range": [self.guid_min, self.guid_max],
            "size_presets": workbench_size_presets(self.size, self.size_min, self.size_max),
        }


def _validate_input(row: dict[str, str]) -> None:
    """在页面写入配置前指出错误，避免保存后静默使用默认范围。"""
    model = row["model"]
    if row["size"] and not SIZE_RE.fullmatch(row["size"]):
        raise ValueError(f"{model} 的默认尺寸格式应为宽x高，例如 832x1216。")
    for field, label in (("steps_range", "步数"), ("size_range", "尺寸"), ("guidance_range", "引导系数")):
        if not row[field]:
            continue
        match = RANGE_RE.fullmatch(row[field])
        if match:
            try:
                caster = float if field == "guidance_range" else int
                lo, hi = map(caster, match.groups())
                if 0 < lo <= hi and math.isfinite(hi):
                    continue
            except (ValueError, OverflowError):
                pass
        raise ValueError(f"{model} 的{label}范围无效，请填写正数区间，最小值不能大于最大值。")


def _settings(row: dict[str, str]) -> ModelSettings:
    step_lo, step_hi = parse_range(row["steps_range"], (STEP_MIN, STEP_MAX), integer=True)
    size_lo, size_hi = parse_range(row["size_range"], (SIZE_MIN, SIZE_MAX), integer=True)
    guid_lo, guid_hi = parse_range(row["guidance_range"], (GUID_MIN, GUID_MAX))
    step_min, step_max = max(1, int(step_lo)), max(1, int(step_hi))
    size_min, size_max = max(1, int(size_lo)), max(1, int(size_hi))
    guid_min, guid_max = max(0.1, guid_lo), max(0.1, guid_hi)
    fallback = normalize_size("1024x1024", "", size_min, size_max)
    default_size = normalize_size(row["size"], fallback, size_min, size_max)
    preset, notes = parse_model_preset(row["model_preset"])
    return ModelSettings(
        model=row["model"], note=row["model_note"],
        step_min=step_min, step_max=step_max, size_min=size_min, size_max=size_max,
        guid_min=guid_min, guid_max=guid_max, default_size=default_size,
        size=normalize_size(preset.get("size"), default_size, size_min, size_max),
        steps=int(clamp_or_default(preset.get("steps"), step_min, step_max,
                                   max(step_min, min(DEFAULT_STEPS, step_max)))),
        guidance=clamp_or_default(preset.get("guidance"), guid_min, guid_max,
                                  max(guid_min, min(DEFAULT_GUIDANCE, guid_max))),
        negative=str(preset.get("negative_prompt") or row["default_negative_prompt"]).strip(),
        preset_notes=notes,
    )


def read_models(config: dict, *, validate: bool = False) -> tuple[list[dict[str, str]], dict[str, ModelSettings]]:
    extra = config.get("modelscope_models", [])
    if extra is None or extra == "":
        extra = []
    if isinstance(extra, str):
        try:
            extra = json.loads(extra)
        except ValueError as exc:
            raise ValueError("魔搭附加模型配置需要是 JSON 数组。") from exc
    if not isinstance(extra, list):
        raise ValueError("魔搭附加模型需要是数组。")
    rows: list[dict[str, str]] = []
    models: dict[str, ModelSettings] = {}
    for index, item in enumerate([config, *extra]):
        if not isinstance(item, dict):
            raise ValueError("魔搭模型配置项必须是对象。")
        row = {key: str(item.get(key) or "").strip() for key in MODEL_FIELDS}
        if isinstance(item.get("model_preset"), dict):
            row["model_preset"] = json.dumps(item["model_preset"], ensure_ascii=False)
        model = row["model"]
        if not model:
            if index == 0:
                raise ValueError("默认魔搭模型 ID 为空，请填写「作者/名称」或选择其他模型设为默认并移除空项。")
            raise ValueError(f"第 {index + 1} 个魔搭模型 ID 为空，请填写「作者/名称」或移除该项。")
        if not MODEL_ID_RE.fullmatch(model):
            raise ValueError(f"魔搭模型 ID 必须是「作者/名称」格式：{model!r}")
        if model in models:
            raise ValueError(f"魔搭模型 ID 重复：{model}")
        if validate:
            _validate_input(row)
        try:
            models[model] = _settings(row)
        except (ValueError, OverflowError) as exc:
            raise ValueError(f"请检查 {model} 的参数范围和推荐参数。") from exc
        rows.append(row)
    return rows, models
