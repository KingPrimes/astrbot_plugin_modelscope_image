"""astrbot_plugin_modelscope_image 插件页面的后端 API。

路由   /{插件名}/page/xxx
读请求 await request.json(default={})
前端   window.AstrBotPluginView 这个 Bridge

本插件不在运行期读 self.config，而是在 __init__ 里把配置**解析成实例属性**
（self.model / self.models 等）。所以保存配置后必须重新调
一次 _load_config()，否则新值不生效。
"""

from __future__ import annotations

import asyncio
import base64
import json
import math
import re
import time
from contextvars import Context
from dataclasses import asdict, dataclass, field

import aiohttp
from astrbot.api import logger
from astrbot.api.web import request

from .constants import (
    LORA_DEFAULT_WEIGHT,
    LORA_MAX_ENTRIES,
    LORA_MAX_PER_CALL,
    LORA_MAX_WEIGHT,
    LORA_MIN_WEIGHT,
    MAX_IMAGE_BYTES,
    MAX_IMAGES_PER_CALL,
    MAX_REFERENCE_IMAGES,
    MODEL_ID_RE,
    NEGATIVE_PROMPT_MAX_LEN,
    PLUGIN_NAME,
    PROMPT_MAX_LEN,
)
from .error_text import DrawInputError, sanitize_error_text
from .image_history import HISTORY_PAGE_SIZE
from .image_result import (
    ReferenceImage,
    describe_download_failure,
    download_image,
    validate_reference_image,
)
from .lora_store import clamp_lora_weight, model_loras, parse_lora_weight_overrides
from .model_catalog import (
    CATALOG_PAGE_SIZE,
    CATALOG_URL,
    image_model_card,
    image_model_versions,
    model_card,
    model_id,
    search_catalog,
)
from .modelscope_models import MODEL_FIELDS, read_models
from .ms_client import describe_draw_failure
from .provider_models import list_provider_models
from .providers import (
    DEFAULT_MODELSCOPE_URL,
    IMAGIFLY_REFERENCE_BYTES,
    IMAGIFLY_URL,
    LEGACY_PROVIDER,
    MAX_PROFILES,
    PROTOCOLS,
    http_base_url,
    imagifly_steps,
    modelscope_position,
    provider_api_key,
    read_providers,
    read_timeout_seconds,
    valid_aspect,
    valid_models_path,
    valid_quality,
    valid_size,
)

PAGE_API_PREFIX = f"/{PLUGIN_NAME}/page"

_TRUE_WORDS = {"1", "true", "yes", "on", "是", "开"}
_MODEL_VERSION_RE = re.compile(r"[A-Za-z0-9_.-]{1,64}")
_DRAFT_LIMITS = {
    "prompt": PROMPT_MAX_LEN,
    "negative_prompt": NEGATIVE_PROMPT_MAX_LEN,
    "size": 32,
    "steps": 32,
    "guidance": 32,
    "seed": 32,
    "provider_id": 64,
    "aspect": 32,
    "quality": 16,
    "timeout_seconds": 16,
    "operation": 16,
}


@dataclass(slots=True)
class _Workbench:
    draft: dict = field(default_factory=dict)
    revision: int = 0
    job: dict | None = None
    result: dict | None = None
    task: asyncio.Task[None] | None = None


def _read_draft(data: dict) -> dict:
    raw = data.get("draft")
    if not isinstance(raw, dict):
        raise ValueError("工作台草稿格式无效")
    draft: dict[str, str | list[str] | dict[str, float]] = {}
    for key, limit in _DRAFT_LIMITS.items():
        value = raw.get(key, "")
        if not isinstance(value, str) or len(value) > limit:
            raise ValueError(f"工作台字段 {key} 格式或长度无效")
        draft[key] = value
    loras = raw.get("loras", [])
    if not isinstance(loras, list) or len(loras) > LORA_MAX_PER_CALL or not all(
        isinstance(alias, str) and 0 < len(alias) <= 16 for alias in loras
    ):
        raise ValueError("工作台 LoRA 选择无效")
    draft["loras"] = loras
    raw_weights = raw.get("lora_weights") or {}
    if not isinstance(raw_weights, dict) or len(raw_weights) > LORA_MAX_PER_CALL or not all(
        isinstance(alias, str) and 0 < len(alias) <= 16 for alias in raw_weights
    ):
        raise ValueError("工作台 LoRA 权重格式无效")
    selected = {alias.casefold() for alias in loras}
    if any(alias.casefold() not in selected for alias in raw_weights):
        raise ValueError("工作台 LoRA 权重必须对应已选择的 LoRA")
    weights: dict[str, float] = {}
    for alias, value in raw_weights.items():
        if value is None or isinstance(value, bool):
            raise ValueError("工作台 LoRA 权重必须是数字")
        try:
            number = float(value)
        except (TypeError, ValueError) as exc:
            raise ValueError("工作台 LoRA 权重必须是数字") from exc
        if not math.isfinite(number):
            raise ValueError("工作台 LoRA 权重必须是有限数字")
        # 0.4~1.0：过低权重可能让 LoRA 不生效，越界统一夹取
        weights[alias] = clamp_lora_weight(number)
    draft["lora_weights"] = weights
    return draft


def _ok(data: dict) -> dict:
    return {"status": "ok", "data": data}


def _err(message: str, **extra) -> dict:
    payload = {"status": "error", "message": message}
    payload.update(extra)
    return payload


def _mask_key(key: str) -> str:
    key = (key or "").strip()
    if not key:
        return ""
    if len(key) <= 12:
        return "****"
    return f"{key[:6]}****{key[-4:]}"


class ImageWebApi:
    """文生图工作台的接口。"""

    # 页面允许改的键。只认这些，避免页面往配置里塞任意字段
    _EDITABLE: dict[str, type] = {
        "api_url": str,
        "model": str,
        "model_note": str,
        "size": str,
        "steps_range": str,
        "size_range": str,
        "guidance_range": str,
        "model_preset": str,
        "default_negative_prompt": str,
        "timeout_seconds": int,
        "max_images_per_call": int,
        "show_params": bool,
        "llm_view_images": bool,
    }

    def __init__(self, plugin) -> None:
        self.plugin = plugin
        self._lora_scope: tuple[str, dict[str, str], float] | None = None
        self._workbenches: dict[tuple[str, str], _Workbench] = {}

    def _secret_values(self) -> tuple[str, ...]:
        getter = getattr(self.plugin, "_secret_values", None)
        return getter() if callable(getter) else ()

    def _error_text(self, error: object, limit: int = 300) -> str:
        return sanitize_error_text(error, self._secret_values(), limit=limit, hide_urls=True)

    def register(self, context) -> None:
        register = getattr(context, "register_web_api", None)
        if register is None:
            logger.warning("当前 AstrBot 不支持 register_web_api，页面不可用")
            return
        register(
            f"{PAGE_API_PREFIX}/config",
            self.get_config,
            ["GET"],
            "文生图页面：读取配置（密钥打码）",
        )
        register(
            f"{PAGE_API_PREFIX}/config",
            self.save_config,
            ["POST"],
            "文生图页面：保存配置并立即生效",
        )
        register(
            f"{PAGE_API_PREFIX}/generate",
            self.generate,
            ["POST"],
            "文生图页面：试画一张并返回图片",
        )
        register(
            f"{PAGE_API_PREFIX}/workbench",
            self.get_workbench,
            ["GET"],
            "文生图页面：恢复草稿、进度和图片",
        )
        register(
            f"{PAGE_API_PREFIX}/workbench",
            self.update_workbench,
            ["POST"],
            "文生图页面：保存草稿或启动后台出图",
        )
        register(
            f"{PAGE_API_PREFIX}/history",
            self.get_history,
            ["GET"],
            "文生图页面：分页读取历史图片缩略图",
        )
        register(
            f"{PAGE_API_PREFIX}/history/detail",
            self.get_history_detail,
            ["GET"],
            "文生图页面：读取历史原图及生成参数",
        )
        register(
            f"{PAGE_API_PREFIX}/history/delete",
            self.delete_history,
            ["POST"],
            "文生图页面：删除选中的历史图片",
        )
        register(
            f"{PAGE_API_PREFIX}/loras",
            self.get_loras,
            ["GET"],
            "文生图页面：读取当前模型的 LoRA 白名单",
        )
        register(
            f"{PAGE_API_PREFIX}/loras",
            self.save_loras,
            ["POST"],
            "文生图页面：保存当前模型的 LoRA 白名单",
        )
        register(
            f"{PAGE_API_PREFIX}/loras/search",
            self.search_loras,
            ["POST"],
            "文生图页面：浏览与当前绘图模型同系列的 LoRA",
        )
        register(
            f"{PAGE_API_PREFIX}/models",
            self.search_models,
            ["POST"],
            "文生图页面：浏览魔搭绘图主模型",
        )
        register(
            f"{PAGE_API_PREFIX}/models/versions",
            self.get_model_versions,
            ["GET"],
            "文生图页面：读取魔搭图片模型的版本分类",
        )
        register(
            f"{PAGE_API_PREFIX}/providers/models",
            self.get_provider_models,
            ["POST"],
            "文生图页面：读取自定义接口的模型列表",
        )

    async def get_provider_models(self) -> dict:
        if not request.username:
            return _err("请登录 AstrBot 控制台后获取模型。")
        data = await request.json(default={})
        if not isinstance(data, dict):
            return _err("模型列表查询参数无效。")
        fields = ("id", "api_url", "protocol", "models_path", "api_key", "page_token")
        limits = (64, 512, 32, 32, 1024, 2048)
        values = [data.get(key, "") for key in fields]
        if any(not isinstance(value, str) or len(value) > limit
               for value, limit in zip(values, limits, strict=True)):
            return _err("模型列表查询参数无效。")
        identifier, api_url, protocol, models_path, api_key, page_token = values
        if protocol not in PROTOCOLS or not valid_models_path(protocol, models_path):
            return _err("请选择有效的协议和模型列表路径。")
        try:
            api_url = http_base_url(api_url.strip())
            api_key = provider_api_key(
                api_key.strip(), identifier, api_url, protocol, self.plugin.providers,
            )
        except ValueError as exc:
            return _err(self._error_text(exc))

        # 配置页既能使用保存的密钥，也能用尚未保存的密钥获取模型。
        secrets = (*self._secret_values(), api_key, page_token)
        try:
            return _ok(await list_provider_models(api_url, api_key, protocol, models_path, page_token))
        except ValueError as exc:
            return _err(sanitize_error_text(exc, secrets, hide_urls=True))
        except (aiohttp.ClientError, TimeoutError) as exc:
            detail = sanitize_error_text(exc, secrets, hide_urls=True)
            suffix = f"：{detail}" if detail else ""
            return _err(f"无法连接模型列表接口，可手动填写模型 ID{suffix}")

    async def search_models(self) -> dict:
        return await self._search_image_catalog("Checkpoint")

    async def search_loras(self) -> dict:
        return await self._search_image_catalog("LoRA")

    async def _get_lora_scope(self, active_model: str) -> dict[str, str] | None:
        cached = self._lora_scope
        if cached and cached[0] == active_model and cached[2] > time.monotonic():
            return cached[1]

        records, _ = await search_catalog(active_model, page_size=8)
        for record in records:
            if model_id(record).casefold() != active_model.casefold():
                continue
            card = model_card(record)
            if card and (card["version"] or card["family"]):
                scope = {
                    "model_id": active_model,
                    "version": card["version"],
                    "version_name": card["version_name"],
                    "family": card["family"],
                    "family_name": card["family_name"],
                }
                self._lora_scope = (active_model, scope, time.monotonic() + 300)
                return scope
            break
        return None

    async def _search_image_catalog(self, model_type: str) -> dict:
        data = await request.json(default={})
        if not isinstance(data, dict):
            return _err("模型查询参数需要是对象")
        query = data.get("query", "")
        version = data.get("version", "")
        page = data.get("page", 1)
        if not isinstance(query, str) or len(query) > 120:
            return _err("搜索词最多 120 个字符")
        if not isinstance(version, str) or (version and not _MODEL_VERSION_RE.fullmatch(version)):
            return _err("模型版本格式无效")
        if type(page) is not int or page < 1:
            return _err("页码必须是正整数")

        filters = {"aigc_type": model_type}
        scope = None
        scope_field = "version"
        try:
            if model_type == "LoRA":
                active_model = data.get("model", self.plugin.model)
                if not isinstance(active_model, str) or active_model not in self.plugin.models:
                    return _err("请选择已保存的魔搭模型。")
                scope = await self._get_lora_scope(active_model)
                if not scope:
                    return _err("魔搭目录未提供当前主模型的系列信息，可手动添加 LoRA。")
                if scope["version"]:
                    filters["sub_vision_foundation"] = scope["version"]
                else:
                    scope_field = "family"
                    filters["vision_foundation"] = scope["family"]
            elif version:
                filters["sub_vision_foundation"] = version
            models, has_more = await search_catalog(
                query.strip(), page=page, page_size=CATALOG_PAGE_SIZE, filters=filters
            )
        except (aiohttp.ClientError, TimeoutError, ValueError) as exc:
            logger.warning("读取魔搭模型目录失败：%s", self._error_text(exc, 500))
            detail = self._error_text(exc)
            return _err(f"魔搭模型目录暂不可用，可手动填写模型 ID。{detail}".rstrip())

        items = [card for record in models if (card := image_model_card(record, model_type))]
        result = {"items": items, "has_more": has_more}
        if scope:
            if scope["model_id"] not in self.plugin.models:
                return _err("当前绘图主模型已更改，请重新打开 LoRA 选择。")
            result.update(
                items=[card for card in items if card[scope_field] == scope[scope_field]],
                scope=scope,
                source=CATALOG_URL,
            )
        return _ok(result)

    async def get_model_versions(self) -> dict:
        try:
            versions = await image_model_versions()
        except (aiohttp.ClientError, TimeoutError, ValueError) as exc:
            logger.warning("读取魔搭模型版本失败：%s", self._error_text(exc, 500))
            detail = self._error_text(exc)
            return _err(f"魔搭模型版本暂不可用。{detail}".rstrip())
        return _ok({"versions": versions})

    # ── GET config ───────────────────────────────────────

    async def get_config(self) -> dict:
        p = self.plugin
        cfg = p.config if isinstance(p.config, dict) else {}
        key = str(cfg.get("api_key") or "").strip()
        profiles = []
        for profile in p.providers:
            public = asdict(profile)
            del public["api_key"]
            profiles.append(public)
        active = p.active_provider
        return _ok(
            {
                "provider_profiles": profiles,
                "default_provider": p.default_provider,
                "modelscope_position": p.modelscope_position,
                "provider_protocols": PROTOCOLS,
                "imagifly_url": IMAGIFLY_URL,
                "imagifly_reference_max_bytes": IMAGIFLY_REFERENCE_BYTES,
                "provider_limit": MAX_PROFILES,
                "max_images_per_call": p.max_images_per_call,
                "max_images_limit": MAX_IMAGES_PER_CALL,
                "reference_image_limit": MAX_REFERENCE_IMAGES,
                "reference_image_max_bytes": MAX_IMAGE_BYTES,
                "api_url": str(cfg.get("api_url") or ""),
                "api_key_masked": _mask_key(key),
                "has_key": bool(key),
                **p.model_rows[0],
                "modelscope_models": p.model_rows[1:],
                "model_settings": {key: value.workbench_settings() for key, value in p.models.items()},
                "timeout_seconds": int(cfg.get("timeout_seconds") or 280),
                "show_params": bool(cfg.get("show_params", True)),
                "llm_view_images": p.llm_view_images,
                # 解析后的实际生效值，方便对照
                "effective": {
                    **p.models[p.model].workbench_settings(),
                    "provider": {"id": active.id, "name": active.name, "model": active.model,
                                 "protocol": active.protocol, "size": active.size},
                },
            }
        )

    # ── POST config ──────────────────────────────────────

    async def save_config(self) -> dict:
        data = await request.json(default={})
        if not isinstance(data, dict):
            return _err("配置格式无效。")
        p = self.plugin
        updated: dict = {}

        for key, caster in self._EDITABLE.items():
            if key not in data:
                continue
            raw = data[key]
            if caster is bool:
                updated[key] = (
                    raw
                    if isinstance(raw, bool)
                    else str(raw).strip().lower() in _TRUE_WORDS
                )
            elif caster is str:
                updated[key] = str(raw or "").strip()
            else:
                try:
                    updated[key] = caster(raw)
                except (TypeError, ValueError):
                    return _err(f"{key} 需要整数")

        if "timeout_seconds" in updated and not (30 <= updated["timeout_seconds"] <= 3600):
            return _err("出图超时要在 30~3600 秒之间")
        if "max_images_per_call" in updated and not 1 <= updated["max_images_per_call"] <= MAX_IMAGES_PER_CALL:
            return _err(f"单次出图张数上限必须在 1 到 {MAX_IMAGES_PER_CALL} 之间")

        # 密钥：留空或回传打码值都表示不改
        new_key = str(data.get("api_key", "") or "").strip()
        if new_key and "****" not in new_key:
            updated["api_key"] = new_key

        try:
            if "modelscope_models" in data:
                updated["modelscope_models"] = data["modelscope_models"]
            if "modelscope_models" in updated or any(key in updated for key in MODEL_FIELDS):
                rows, _ = read_models({**p.config, **updated}, validate=True)
                if "modelscope_models" in updated:
                    updated["modelscope_models"] = json.dumps(rows[1:], ensure_ascii=False, indent=2)
            if "api_url" in updated:
                old_url = http_base_url(p.api_url)
                updated["api_url"] = http_base_url(updated["api_url"] or DEFAULT_MODELSCOPE_URL)
                if p.api_key and updated["api_url"] != old_url and "api_key" not in updated:
                    raise ValueError("魔搭接口地址已更改，请重新填写 API Key。")
            if any(key in data for key in ("provider_profiles", "default_provider", "modelscope_position")):
                if not request.username:
                    return _err("请登录 AstrBot 控制台后保存接口。")
                default = data.get("default_provider", p.default_provider)
                profiles = read_providers(
                    data.get("provider_profiles", p.config.get("provider_profiles")),
                    default, p.providers,
                )
                updated["provider_profiles"] = json.dumps(
                    [asdict(profile) for profile in profiles], ensure_ascii=False, indent=2,
                )
                updated["default_provider"] = default
                updated["modelscope_position"] = modelscope_position(
                    data.get("modelscope_position", p.modelscope_position), profiles,
                )
        except (TypeError, ValueError) as exc:
            return _err(str(exc))

        if not updated:
            return _err("没有需要保存的改动")

        saver = getattr(p.config, "save_config", None)
        try:
            if saver is None:
                p.config.update(updated)
            else:
                saver(updated)
        except Exception as exc:
            logger.error("保存配置失败：%s", exc)
            return _err("保存配置失败，请查看插件日志。")

        # 关键：本插件把配置解析成实例属性，必须重新解析才能生效
        try:
            p._load_config(p.config)
        except Exception as exc:
            logger.error("重新加载配置失败：%s", exc)
            return _err(f"配置已写入，但重新加载失败：{exc}")

        logger.info("页面配置已保存并生效：%s", ", ".join(updated.keys()))
        return _ok({"saved": list(updated.keys())})

    # ── 工作台草稿与后台出图 ──────────────────────────────

    async def get_workbench(self) -> dict:
        username = request.username
        if not username:
            return _err("请登录 AstrBot 控制台后打开工作台。")
        workspace = request.query.get("workspace", "") or LEGACY_PROVIDER
        if workspace not in (LEGACY_PROVIDER, "api"):
            return _err("工作台类型无效")
        state = self._workbenches.get((username, workspace))
        if state is None:
            return _ok({"draft": {}, "revision": 0, "job": None})
        draft = state.draft
        if workspace == LEGACY_PROVIDER and draft and draft.get("model") not in self.plugin.models:
            draft = {
                "prompt": draft.get("prompt", ""),
                "loras": [],
                "lora_weights": {},
                "model": self.plugin.model,
            }
        payload = {"draft": draft, "revision": state.revision, "job": state.job}
        if state.result and str(state.result["id"]) != request.query.get("result_id"):
            payload["result"] = state.result
        return _ok(payload)

    async def update_workbench(self) -> dict:
        username = request.username
        if not username:
            return _err("请登录 AstrBot 控制台后打开工作台。")
        data = await request.json(default={})
        revision = data.get("revision") if isinstance(data, dict) else None
        if type(revision) is not int or not 0 < revision < 2**53:
            return _err("工作台草稿版本无效")
        try:
            draft = _read_draft(data)
        except ValueError as exc:
            return _err(str(exc))

        workspace = data.get("workspace", "") or LEGACY_PROVIDER
        if workspace not in (LEGACY_PROVIDER, "api"):
            return _err("工作台类型无效")
        if workspace == LEGACY_PROVIDER:
            model = data["draft"].get("model", self.plugin.model)
            if not isinstance(model, str) or model not in self.plugin.models:
                return _err("绘图模型已更改，请刷新工作台后重新选择模型。")
            draft["model"] = model
        else:
            draft["loras"] = []
            draft["lora_weights"] = {}
        state = self._workbenches.setdefault((username, workspace), _Workbench())
        if revision > state.revision:
            state.draft = draft
            state.revision = revision
        if data.get("generate") is not True:
            return _ok({"revision": state.revision})
        if not draft["prompt"].strip():
            return _err("提示词不能为空")
        if (state.task and not state.task.done()) or (state.job and state.job["id"] >= revision):
            return _ok({"job": state.job})

        inputs = {**draft, "lora_names": ",".join(draft["loras"])}
        if workspace == "api":
            provider = next((item for item in self.plugin.providers if item.id == draft["provider_id"]), None)
            if provider is None:
                return _err("请选择已保存的 API 绘图接口。")
            operation = draft["operation"] or "generate"
            if operation not in ("generate", "reference", "edit"):
                return _err("生成方式无效。")
            reference_items = data.get("references", [])
            if not isinstance(reference_items, list) or len(reference_items) > MAX_REFERENCE_IMAGES:
                return _err(f"每次最多使用 {MAX_REFERENCE_IMAGES} 张参考图。")
            if bool(reference_items) != (operation != "generate"):
                return _err("参考图生图或修改图片需要至少一张参考图。")
            inputs["references"] = reference_items
            try:
                read_timeout_seconds(draft["timeout_seconds"])
                if provider.protocol == "imagifly":
                    imagifly_steps(draft["steps"])
            except ValueError as exc:
                return _err(str(exc))
            if draft["size"] and not valid_size(provider.protocol, draft["size"]):
                return _err("尺寸格式无效，请选择接口支持的尺寸。")
            if draft["aspect"] and not valid_aspect(provider.protocol, draft["aspect"]):
                return _err("宽高比选项无效。")
            if draft["quality"] and not valid_quality(provider.protocol, draft["quality"]):
                return _err("画质选项无效。")
        elif data.get("workspace") == LEGACY_PROVIDER:
            inputs["provider_id"] = LEGACY_PROVIDER
        else:
            inputs["provider_id"] = ""
        if workspace != "api":
            inputs.pop("timeout_seconds", None)
            inputs.pop("operation", None)
        state.job = {"id": revision, "status": "running", "started_at": time.time()}
        state.task = asyncio.create_task(
            self._run_workbench(state, state.job, inputs), context=Context()
        )
        return _ok({"job": state.job})

    async def _run_workbench(self, state: _Workbench, job: dict, inputs: dict) -> None:
        try:
            response = await self._generate_image(inputs)
        except asyncio.CancelledError:
            job.update(status="failed", message="出图任务已取消。")
            raise
        except Exception:  # noqa: BLE001
            logger.exception("工作台后台出图失败")
            job.update(status="failed", message="工作台出图失败，请查看插件日志。")
        else:
            if response["status"] == "ok":
                state.result = {"id": job["id"], **response["data"]}
                job["status"] = "succeeded"
            else:
                job.update(status="failed", message=response["message"])

    async def close(self) -> None:
        tasks = [state.task for state in self._workbenches.values() if state.task and not state.task.done()]
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        self._workbenches.clear()

    # ── POST generate ────────────────────────────────────

    async def generate(self) -> dict:
        data = await request.json(default={})
        if isinstance(data, dict) and data.get("references") and not request.username:
            return _err("请登录 AstrBot 控制台后使用参考图。")
        return await self._generate_image(data if isinstance(data, dict) else {})

    def _read_references(self, items: list) -> tuple[ReferenceImage, ...]:
        images = []
        for item in items:
            if not isinstance(item, dict):
                raise DrawInputError("参考图格式无效。")
            if item.get("type") == "upload" and isinstance(item.get("data"), str):
                raw = item["data"]
            elif item.get("type") == "history" and isinstance(item.get("id"), str):
                try:
                    raw = self.plugin.image_history.read_original(item["id"])
                except OSError as exc:
                    raise DrawInputError("所选历史图片已无法读取，请重新选择。") from exc
            else:
                raise DrawInputError("参考图来源无效。")
            images.append(validate_reference_image(raw))
        return tuple(images)

    async def _generate_image(self, data: dict) -> dict:
        p = self.plugin

        prompt = str(data.get("prompt", "") or "").strip()
        if not prompt:
            return _err("提示词不能为空")

        def _int(value, default: int) -> int:
            try:
                return int(value)
            except (TypeError, ValueError):
                return default

        def _float(value, default: float) -> float:
            try:
                return float(value)
            except (TypeError, ValueError):
                return default

        started = time.monotonic()
        secrets = self._secret_values()
        try:
            overrides = {key: str(data[key]).strip()
                         for key in ("provider_id", "aspect", "quality") if data.get(key)}
            timeout_seconds = read_timeout_seconds(data.get("timeout_seconds"))
            items = data.get("references", [])
            if not isinstance(items, list) or len(items) > MAX_REFERENCE_IMAGES:
                return _err(f"每次最多使用 {MAX_REFERENCE_IMAGES} 张参考图。")
            operation = data.get("operation") or "generate"
            lora_weights, invalid_weights = parse_lora_weight_overrides(data.get("lora_weights"))
            if invalid_weights:
                return _err(f"LoRA 权重必须是 {LORA_MIN_WEIGHT}~{LORA_MAX_WEIGHT} 之间的数字")
            refs = await asyncio.to_thread(self._read_references, items) if items else ()
            if items:
                secrets = self._secret_values()
            provider_id = overrides.get("provider_id")
            provider = (next((item for item in p.providers if item.id == provider_id), None)
                        if provider_id else p.active_provider)
            if provider_id == LEGACY_PROVIDER or (not provider_id and p.active_provider.protocol == LEGACY_PROVIDER):
                model = data.get("model", p.model)
                if not isinstance(model, str) or model not in p.models:
                    return _err("请选择已保存的魔搭模型。")
                overrides["modelscope_model"] = model
            steps = (imagifly_steps(data.get("steps", "")) if provider and provider.protocol == "imagifly"
                     else _int(data.get("steps"), 0))
            generated, used = await p._generate(
                prompt,
                size=str(data.get("size", "") or "").strip(),
                steps=steps,
                guidance=_float(data.get("guidance"), 0.0),
                seed=_int(data.get("seed"), -1),
                negative_prompt=str(data.get("negative_prompt", "") or "").strip(),
                lora_names=str(data.get("lora_names", "") or "").strip(),
                lora_weights=lora_weights,
                **({"api_timeout_seconds": timeout_seconds} if timeout_seconds is not None else {}),
                **({"reference_images": refs, "operation": operation} if refs or operation != "generate" else {}),
                **overrides,
            )
        except asyncio.CancelledError:
            logger.warning("页面出图被取消")
            raise
        except Exception as exc:  # noqa: BLE001 任何失败都要回给页面
            logger.error("页面出图失败：%s", sanitize_error_text(exc, secrets, limit=500, hide_urls=True))
            return _err(describe_draw_failure(exc, secrets))

        source_url = generated if isinstance(generated, str) else None
        try:
            raw, mime = await download_image(generated) if isinstance(generated, str) else generated
        except (aiohttp.ClientError, TimeoutError, ValueError) as exc:
            detail = describe_download_failure(exc)
            logger.error("下载图片失败：%s", detail)
            return _err(f"图片下载失败：{detail}", params=used)

        elapsed = int((time.monotonic() - started) * 1000)
        archive_id = await p.save_image_history(raw, mime, "workbench", prompt, used)
        logger.info(
            "页面出图成功 耗时=%dms 大小=%d字节 seed=%s",
            elapsed,
            len(raw),
            used.get("seed"),
        )
        return _ok(
            {
                "image_b64": base64.b64encode(raw).decode("ascii"),
                "mime": mime,
                "bytes": len(raw),
                "elapsed_ms": elapsed,
                "params": used,
                "source_url": source_url,
                "archive_id": archive_id,
            }
        )

    async def get_history(self) -> dict:
        if not request.username:
            return _err("请登录 AstrBot 控制台后查看图片历史。")
        try:
            page = int(request.query.get("page", "1"))
        except (TypeError, ValueError):
            return _err("页码必须是正整数")
        if page < 1:
            return _err("页码必须是正整数")
        try:
            page_size = int(request.query.get("page_size", str(HISTORY_PAGE_SIZE)))
            return _ok(await asyncio.to_thread(self.plugin.image_history.page, page, page_size))
        except (TypeError, ValueError):
            return _err("每页图片数量无效。")
        except OSError as exc:
            logger.warning("读取出图历史失败：%s", exc)
            return _err("读取图片历史失败，请重试。")

    async def get_history_detail(self) -> dict:
        if not request.username:
            return _err("请登录 AstrBot 控制台后查看图片历史。")
        item_id = request.query.get("id", "")
        try:
            return _ok(await asyncio.to_thread(self.plugin.image_history.read, item_id))
        except FileNotFoundError:
            return _err("这张图片已过期或不存在，请刷新历史。")
        except (OSError, TypeError, ValueError) as exc:
            logger.warning("读取历史图片失败：%s", exc)
            return _err("读取历史图片失败，请重试。")

    async def delete_history(self) -> dict:
        if not request.username:
            return _err("请登录 AstrBot 控制台后删除图片历史。")
        data = await request.json(default={})
        ids = data.get("ids") if isinstance(data, dict) else None
        if not isinstance(ids, list):
            return _err("请选择要删除的历史图片。")
        try:
            result = await asyncio.to_thread(self.plugin.image_history.delete, ids)
        except ValueError as exc:
            return _err(str(exc))
        except OSError as exc:
            logger.warning("删除图片历史失败：%s", exc)
            return _err("删除图片历史失败，请重试。")
        removed = set(result["deleted"] + result["missing"])
        for state in self._workbenches.values():
            if state.result and state.result.get("archive_id") in removed:
                state.result["archive_id"] = None
        self.plugin.forget_references(removed)
        return _ok(result)

    # ── LoRA 白名单 ──────────────────────────────────────

    async def get_loras(self) -> dict:
        p = self.plugin
        model = request.query.get("model", p.model)
        if not isinstance(model, str) or model not in p.models:
            return _err("请选择已保存的魔搭模型。")
        store = p._load_lora_store()
        return _ok(
            {
                "model": model,
                "max_entries": LORA_MAX_ENTRIES,
                "max_per_call": LORA_MAX_PER_CALL,
                "entries": model_loras(store.get("entries", []), model),
            }
        )

    async def save_loras(self) -> dict:
        p = self.plugin
        data = await request.json(default={}) or {}
        model = data.get("model") if isinstance(data, dict) else None
        if not isinstance(model, str) or model not in p.models:
            return _err("绘图模型已更改，请刷新页面后再保存白名单。")
        entries = data.get("entries")
        if not isinstance(entries, list):
            return _err("entries 必须是数组")
        if len(entries) > LORA_MAX_ENTRIES:
            return _err(f"每个模型的白名单最多 {LORA_MAX_ENTRIES} 条")

        seen: set[str] = set()
        cleaned: list[dict] = []
        for e in entries:
            if not isinstance(e, dict):
                return _err("entries 项必须是对象")
            model_id = str(e.get("model_id") or "").strip()
            alias = str(e.get("alias") or "").strip()[:16].rstrip()
            if e.get("base_model") and e["base_model"] != model:
                return _err("白名单包含其他绘图模型的 LoRA，请刷新页面后重试。")
            if not MODEL_ID_RE.match(model_id):
                return _err(f"LoRA Model-Id 格式不合法（应为 作者/名称）：{model_id!r}")
            if not alias:
                return _err(f"{model_id} 缺少 alias（给 AI 看的风格短名）")
            if "," in alias or "，" in alias:
                return _err("LoRA 风格短名不能包含逗号，多个风格以逗号分隔。")
            raw_weight = e.get("default_weight", LORA_DEFAULT_WEIGHT)
            if raw_weight is None or raw_weight == "":
                raw_weight = LORA_DEFAULT_WEIGHT
            if isinstance(raw_weight, bool):
                return _err(f"权重必须是数字：{e.get('default_weight')!r}")
            try:
                weight = float(raw_weight)
            except (TypeError, ValueError):
                return _err(f"权重必须是数字：{e.get('default_weight')!r}")
            if not math.isfinite(weight):
                return _err(f"权重必须是有限数字：{raw_weight!r}")
            weight = clamp_lora_weight(weight)

            alias_l = alias.lower()
            id_l = model_id.lower()
            if alias_l in seen or id_l in seen or alias_l == id_l:
                return _err(f"alias 或 Model-Id 重复：{alias} / {model_id}")
            seen.update((alias_l, id_l))

            cleaned.append(
                {
                    "model_id": model_id,
                    "alias": alias,
                    "base_model": model,
                    "default_weight": weight,
                    "note": str(e.get("note") or "")[:50],
                    "enabled": bool(e.get("enabled", True)),
                }
            )

        # 沿用原有文件格式。即使清空当前模型，也要保留其他模型的全部设置。
        store = p._load_lora_store()
        others = [e for e in store["entries"] if not isinstance(e, dict) or e.get("base_model") != model]
        p._save_lora_store({**store, "entries": others + cleaned})

        logger.info(
            "LoRA 白名单已保存：%d 条（模型 %s）", len(cleaned), model
        )
        return _ok({"model": model, "entries": cleaned})
