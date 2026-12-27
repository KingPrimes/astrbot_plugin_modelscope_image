"""魔搭文生图插件的 AstrBot 入口。"""

from __future__ import annotations

import asyncio
import json
import random
import time
from collections import OrderedDict
from typing import TYPE_CHECKING, Any

import aiohttp
from astrbot.api import FunctionTool, ToolExecResult, logger
from astrbot.api.agents import AstrAgentContext, ContextWrapper
from astrbot.api.event import AstrMessageEvent, MessageChain, filter
from astrbot.api.message_components import Image, Plain, Reply
from astrbot.api.provider import ProviderRequest
from astrbot.api.star import Context, Star
from astrbot.api.util import get_astrbot_data_path
from mcp.types import CallToolResult, TextContent
from pydantic.dataclasses import dataclass

from .core import tool_schema
from .core.cmd_parser import COMMAND_NAME, parse_command
from .core.constants import (
    DEFAULT_GUIDANCE,
    DEFAULT_IMAGES_PER_CALL_LIMIT,
    DEFAULT_STEPS,
    GENERATE_MAX_ATTEMPTS,
    LORA_DEFAULT_WEIGHT,
    LORA_MAX_PER_CALL,
    LORA_MAX_WEIGHT,
    LORA_MIN_WEIGHT,
    MAX_IMAGES_PER_CALL,
    MAX_REFERENCE_IMAGES,
    NEGATIVE_PROMPT_MAX_LEN,
    PROMPT_MAX_LEN,
    RETRY_DELAY,
    RETRY_MIN_REMAINING,
    SEED_MAX,
)
from .core.error_text import DrawInputError, sanitize_error_text
from .core.image_history import ImageHistory
from .core.image_result import (
    ReferenceImage,
    describe_download_failure,
    download_image,
    download_image_content,
    make_image_content,
    validate_reference_image,
)
from .core.lora_store import (
    classify_lora_request,
    entry_default_weight,
    load_lora_store,
    lora_store_path,
    parse_lora_weight_overrides,
    save_lora_store,
    select_loras,
    usable_loras,
)
from .core.modelscope_models import ModelSettings, read_models
from .core.ms_client import GenerateError, describe_draw_failure, submit_and_wait
from .core.param_utils import (
    clamp_or_default,
    format_params,
    normalize_size,
    parse_aspect,
)
from .core.provider_client import generate_with_provider
from .core.providers import (
    DEFAULT_MODELSCOPE_URL,
    IMAGE_QUALITIES,
    IMAGIFLY_QUALITIES,
    LEGACY_PROVIDER,
    ImageProvider,
    modelscope_position,
    read_providers,
)

if TYPE_CHECKING:
    from .core.web_api import ImageWebApi

_MISSING_API_KEY = "尚未配置绘图接口的 API Key，请在插件配置中填写并保存。"
_LEGACY_PRESET_NOTES = (
    "WAI-illustrious 系列是 SDXL 动漫底模。guidance 建议 4-7，低于 4 容易跑偏、高于 8 画面发硬；"
    "steps 20-35 足够，超过 40 收益很小。竖版人像 832x1216、横版 1216x832、半身特写 1024x1024。"
    "提示词建议英文，质量词用 masterpiece, best quality。采样方法该接口不支持调整。"
)


@dataclass
class ModelScopeGenerateImageTool(FunctionTool[AstrAgentContext]):
    """声明工具所属插件，由框架管理后台执行及完成反馈。"""

    plugin: Any = None

    async def call(self, context: ContextWrapper[AstrAgentContext], **kwargs) -> ToolExecResult:
        active = self.plugin.active_tool
        if self.name != active.name:
            return json.dumps({
                "ok": False, "reason": "inactive_image_tool",
                "instruction": f"Use the currently enabled image tool {active.name}.",
            })
        # 旧对话可能仍带着已移除的查询参数，不能把查询误当成出图。
        if kwargs.pop("options_only", False):
            return json.dumps({
                "ok": False, "reason": "unsupported_api_options",
                "instruction": f"Use {tool_schema.OPTIONS_TOOL_NAME} for ModelScope settings."
                if self.name == tool_schema.IMAGE_TOOL_NAME else "This tool only generates or edits images.",
            })
        return await self.plugin.llm_modelscope_generate_image(context.context.event, **kwargs)


@dataclass
class ModelScopeOptionsTool(FunctionTool[AstrAgentContext]):
    """当轮返回本地配置，不创建后台任务。"""

    plugin: Any = None

    async def call(self, context: ContextWrapper[AstrAgentContext], **kwargs) -> ToolExecResult:
        return self.plugin.llm_modelscope_get_options(model=kwargs.get("model", ""))


class ModelScopeImagePlugin(Star):
    def __init__(self, context: Context, config: dict):
        super().__init__(context)
        # 保留原始配置对象，页面保存配置时要写回它
        self.config = config
        self._update_legacy_defaults(config)
        self._load_config(config)
        self.image_history = ImageHistory(self._lora_store_path().parent / "image_history")
        self._recent_images: OrderedDict[tuple[str, str, str], str] = OrderedDict()

        description, parameters = tool_schema.build_image_tool_schema()
        self._image_tool = ModelScopeGenerateImageTool(
            name=tool_schema.IMAGE_TOOL_NAME,
            description=description,
            parameters=parameters,
            plugin=self,
            is_background_task=True,
        )
        description, parameters = tool_schema.build_api_tool_schema(self.active_provider.protocol)
        self._api_image_tool = ModelScopeGenerateImageTool(
            name=tool_schema.API_IMAGE_TOOL_NAME,
            description=description, parameters=parameters, plugin=self, is_background_task=True,
        )
        description, parameters = tool_schema.build_options_tool_schema()
        self._options_tool = ModelScopeOptionsTool(
            name=tool_schema.OPTIONS_TOOL_NAME,
            description=description, parameters=parameters, plugin=self, is_background_task=False,
        )
        context.add_llm_tools(self._image_tool, self._api_image_tool, self._options_tool)

        # 插件页面（配置 + 试画）的 API。注册失败不能拖累出图
        self._web_api: ImageWebApi | None = None
        try:
            from .core.web_api import ImageWebApi

            self._web_api = ImageWebApi(self)
            self._web_api.register(context)
        except Exception as exc:  # noqa: BLE001
            logger.warning("页面 API 注册失败：%s", exc)

    async def terminate(self) -> None:
        if self._web_api is not None:
            await self._web_api.close()

    @staticmethod
    def _update_legacy_defaults(config: dict) -> None:
        try:
            preset = json.loads(config.get("model_preset") or "")
        except (TypeError, ValueError):
            return
        if not isinstance(preset, dict) or (
            preset.get("steps"), preset.get("guidance"), preset.get("notes")
        ) != (28, 5.5, _LEGACY_PRESET_NOTES):
            return

        preset.update(
            steps=DEFAULT_STEPS,
            guidance=DEFAULT_GUIDANCE,
            notes="提示词建议使用英文。采样步数与引导系数可按当前模型调整。",
        )
        updated = {"model_preset": json.dumps(preset, ensure_ascii=False, indent=2)}
        if str(config.get("guidance_range") or "").strip() == "1.5-20":
            updated["guidance_range"] = "1-20"
        config.update(updated)
        save = getattr(config, "save_config", None)
        if save:
            try:
                save(updated)
            except OSError as exc:
                logger.warning("保存新版默认出图参数失败：%s", exc)

    def _load_config(self, config: dict) -> None:
        """把配置解析到实例属性。

        单独抽出来是因为本插件不在运行期读 self.config，而是**启动时解析成属性**。
        页面改完配置后要重新调一次这里，否则新值不会生效。
        """
        default_provider = str(config.get("default_provider") or LEGACY_PROVIDER).strip()
        self.providers = read_providers(config.get("provider_profiles"), default_provider)
        self.default_provider = default_provider
        self.modelscope_position = modelscope_position(config.get("modelscope_position"), self.providers)
        self.api_key = str(config.get("api_key") or "").strip()
        self.model_rows, self.models = read_models(config)
        default = next(iter(self.models.values()))
        self.model = default.model
        self.p_size = default.size
        self.api_url = str(
            config.get("api_url") or DEFAULT_MODELSCOPE_URL
        ).rstrip("/") + "/"
        self.show_params = bool(config.get("show_params", True))
        self.llm_view_images = config.get("llm_view_images", True) is True
        self.max_images_per_call = int(clamp_or_default(
            config.get("max_images_per_call"), 1, MAX_IMAGES_PER_CALL, DEFAULT_IMAGES_PER_CALL_LIMIT,
        ))

        # 单次出图的时间预算（秒）。工具由框架在后台执行，不占用
        # agent_runner.config.misc.tool_call_timeout 的计时窗口，所以这里不必再
        # 小于那个值；到点就主动退出、给友好提示，而不是让请求无限挂着。
        self.timeout_seconds = int(
            clamp_or_default(config.get("timeout_seconds"), 30, 3600, 280)
        )

        if hasattr(self, "_api_image_tool"):
            self._api_image_tool.description, self._api_image_tool.parameters = (
                tool_schema.build_api_tool_schema(self.active_provider.protocol)
            )

        logger.info(
            "模型=%s｜默认 %s(%s-%s)｜%s步(%s-%s)｜CFG %.1f(%s-%s)｜负向词 %s 个字符",
            self.model, self.p_size, default.size_min, default.size_max,
            default.steps, default.step_min, default.step_max,
            default.guidance, default.guid_min, default.guid_max, len(default.negative),
        )

    # ================================================================ 工具描述
    def provider_order(self) -> tuple[ImageProvider, ...]:
        legacy = ImageProvider(LEGACY_PROVIDER, "魔搭社区", LEGACY_PROVIDER, self.api_url,
                               self.model, self.api_key, self.p_size)
        index = self.modelscope_position
        configured = (*self.providers[:index], legacy, *self.providers[index:])
        return tuple(sorted(configured, key=lambda item: item.id != self.default_provider))

    @property
    def active_provider(self) -> ImageProvider:
        order = self.provider_order()
        return next((item for item in order if item.api_key), order[0])

    @property
    def active_tool(self) -> FunctionTool:
        return self._image_tool if self.active_provider.protocol == LEGACY_PROVIDER else self._api_image_tool

    @filter.on_llm_request()
    async def prepare_image_tool(self, event: AstrMessageEvent, req: ProviderRequest) -> None:
        """同步本次请求中的公开工具字段，保留宿主的权限检查对象。

        部分宿主版本在组装请求时未传递后台标记，因此在公开请求钩子中补齐。
        只处理已被宿主选入请求的工具，不重新添加被禁用或被人格排除的工具。
        """
        if req.func_tool is None:
            return
        active = self.active_tool
        for name in (tool_schema.IMAGE_TOOL_NAME, tool_schema.API_IMAGE_TOOL_NAME):
            if name != active.name:
                req.func_tool.remove_tool(name)
        if active.name != tool_schema.IMAGE_TOOL_NAME:
            req.func_tool.remove_tool(tool_schema.OPTIONS_TOOL_NAME)
        elif options := req.func_tool.get_tool(tool_schema.OPTIONS_TOOL_NAME):
            options.is_background_task = False
            options.description, options.parameters = tool_schema.build_options_tool_schema(list(self.models))
        tool = req.func_tool.get_tool(active.name)
        if tool is not None:
            tool.is_background_task = True
            # 只修改本次请求的工具描述，API 生图不读取魔搭白名单。
            if active.name == tool_schema.IMAGE_TOOL_NAME:
                choices = self._model_choices(weights=True)
                tool.description, tool.parameters = tool_schema.build_image_tool_schema(choices)
            else:
                tool.description, tool.parameters = active.description, active.parameters

    # ================================================================== 归一化
    def _parse_aspect(self, raw: Any) -> str:
        return parse_aspect(raw)

    # ---------------------------------------------------------------- LoRA 白名单
    def _lora_store_path(self):
        return lora_store_path(get_astrbot_data_path())

    def _load_lora_store(self) -> dict:
        return load_lora_store(self._lora_store_path())

    def _save_lora_store(self, data: dict) -> None:
        save_lora_store(self._lora_store_path(), data)

    def _usable_loras(self, model: str = "") -> list[dict]:
        """当前绘图模型可用的白名单条目（enabled 且 base_model 匹配）。"""
        return usable_loras(self._load_lora_store().get("entries", []), model or self.model)

    @staticmethod
    def _lora_options(entries: list[dict], *, weights: bool) -> list[dict]:
        options = []
        for entry in entries:
            item = {"alias": entry["alias"], "note": entry.get("note", "")}
            if weights:
                item["default_weight"] = entry_default_weight(entry)
            options.append(item)
        return options

    def _model_choices(self, *, weights: bool = False) -> list[dict]:
        """每次读取一份白名单，工具描述与查询结果按相同规则分组。"""
        entries = self._load_lora_store().get("entries", [])
        return [
            {
                "model": model.model, "note": model.note,
                "loras": self._lora_options(usable_loras(entries, model.model), weights=weights),
            }
            for model in self.models.values()
        ]

    def _secret_values(self) -> tuple[str, ...]:
        """在请求前保存当前密钥，避免运行中更新配置后遗漏旧密钥。"""
        return (self.api_key, *(item.api_key for item in self.providers))

    async def save_image_history(
        self, image_data: bytes | str, mime: str, source: str, prompt: str, params: dict,
    ) -> str | None:
        try:
            return await asyncio.to_thread(
                self.image_history.save, image_data, mime, source, prompt.strip(), params,
            )
        except Exception as exc:  # noqa: BLE001
            logger.warning("保存出图历史失败（%s）：%s", source, exc)
            return None

    async def _reference_session(self, event: AstrMessageEvent) -> tuple[str, str, str] | None:
        origin = getattr(event, "unified_msg_origin", "")
        sender = getattr(event, "get_sender_id", None)
        if not origin or sender is None or not (sender_id := sender()):
            return None
        manager = getattr(self.context, "conversation_manager", None)
        if manager is None:
            return None
        try:
            conversation = await manager.get_curr_conversation_id(origin)
        except Exception:  # noqa: BLE001
            logger.debug("无法读取参考图所属会话", exc_info=True)
            return None
        return (origin, sender_id, conversation) if conversation else None

    def _remember_reference(self, session: tuple[str, str, str] | None, archive_id: str | None) -> None:
        if session and archive_id:
            self._recent_images[session] = archive_id
            self._recent_images.move_to_end(session)
            if len(self._recent_images) > 128:
                self._recent_images.popitem(last=False)

    def forget_references(self, removed: set[str]) -> None:
        for session, archive_id in list(self._recent_images.items()):
            if archive_id in removed:
                del self._recent_images[session]

    async def _chat_references(
        self, event: AstrMessageEvent, source: str, session: tuple[str, str, str] | None,
    ) -> tuple[ReferenceImage, ...]:
        if source not in ("auto", "current", "reply", "latest"):
            raise ValueError("参考图来源无效。")
        messages = event.get_messages() if source != "latest" and hasattr(event, "get_messages") else []
        candidates = [item for item in messages if isinstance(item, Image)] if source in ("auto", "current") else []
        if source in ("auto", "reply"):
            candidates.extend(
                image for part in messages if isinstance(part, Reply)
                for image in (part.chain or ()) if isinstance(image, Image)
            )
        if len(candidates) > MAX_REFERENCE_IMAGES:
            raise ValueError(f"最多使用 {MAX_REFERENCE_IMAGES} 张参考图，请减少图片后重试。")
        if candidates:
            references = []
            for image in candidates:
                try:
                    encoded = await image.convert_to_base64()
                except Exception as exc:  # noqa: BLE001
                    raise ValueError("无法读取聊天中的参考图，请重新发送图片。") from exc
                references.append(await asyncio.to_thread(validate_reference_image, encoded))
            return tuple(references)
        if source in ("auto", "latest") and session and (archive_id := self._recent_images.get(session)):
            try:
                raw = await asyncio.to_thread(self.image_history.read_original, archive_id)
            except OSError as exc:
                raise ValueError("上一张生成的图片已无法读取，请重新发送图片。") from exc
            return (await asyncio.to_thread(validate_reference_image, raw),)
        raise ValueError("找不到参考图，请发送图片或引用包含图片的消息。")

    # ==================================================================== 出图
    async def _generate(
        self,
        prompt: str,
        size: str = "",
        steps: int | str = 0,
        guidance: float = 0,
        seed: int = -1,
        negative_prompt: str = "",
        lora_names: str = "",
        aspect: str = "",
        quality: str = "",
        provider_id: str = "",
        api_timeout_seconds: int | None = None,
        reference_images: tuple[ReferenceImage, ...] = (),
        operation: str = "generate",
        modelscope_model: str = "",
        lora_weights: dict[str, float] | None = None,
    ) -> tuple[str | tuple[bytes, str], dict]:
        """使用默认接口出图，接口故障时按配置顺序尝试备用接口。"""
        prompt = (prompt or "").strip()
        if not prompt:
            raise DrawInputError("提示词不能为空")
        if len(prompt) > PROMPT_MAX_LEN:
            raise DrawInputError(
                f"提示词长度 {len(prompt)} 字符，超过接口上限 {PROMPT_MAX_LEN}，请精简后再试"
            )
        if operation not in ("generate", "reference", "edit") or bool(reference_images) != (operation != "generate"):
            raise DrawInputError("参考图生图或修改图片需要至少一张参考图。")
        if modelscope_model and modelscope_model not in self.models:
            raise DrawInputError("所选魔搭模型已被移除，请重新选择。")
        order = self.provider_order()
        if provider_id:
            selected = next((item for item in order if item.id == provider_id), None)
            if selected is None:
                raise DrawInputError("所选绘图接口已被移除，请重新选择。")
            order = (selected,)
        providers = [item for item in order if item.api_key]
        if not providers:
            raise DrawInputError(_MISSING_API_KEY)
        if reference_images:
            providers = [item for item in providers if item.protocol != LEGACY_PROVIDER]
            if not providers:
                raise DrawInputError("请配置支持图片输入的 API 绘图接口。")
        if providers[0].protocol == "imagifly":
            if quality and quality not in IMAGIFLY_QUALITIES:
                raise DrawInputError("Imagifly 画质必须是 standard 或 high。")
        elif quality and quality not in IMAGE_QUALITIES:
            raise DrawInputError("画质必须是 auto、low、medium 或 high。")
        failures = []
        secrets = self._secret_values()
        default_timeout = self.timeout_seconds
        fallback_aspect = aspect
        if not fallback_aspect and size and size.casefold() != "auto":
            fallback_aspect = size
        for index, provider in enumerate(providers):
            try:
                if provider.protocol == LEGACY_PROVIDER:
                    legacy_size = (self._parse_aspect(aspect) or size) if index == 0 else self._parse_aspect(fallback_aspect)
                    image, used = await self._generate_modelscope(
                        prompt, legacy_size, steps if index == 0 and isinstance(steps, int) else 0,
                        guidance if index == 0 else 0, seed if index == 0 else -1,
                        negative_prompt if index == 0 else "", lora_names if index == 0 else "",
                        settings=self.models[modelscope_model or self.model],
                        retry=index + 1 == len(providers),
                        lora_weights=lora_weights if index == 0 else None,
                    )
                    if index + 1 < len(providers):
                        try:
                            image = await download_image(image)
                        except (ValueError, aiohttp.ClientError) as exc:
                            raise GenerateError(
                                f"无法读取魔搭返回的图片：{describe_download_failure(exc)}", retryable=True
                            ) from exc
                else:
                    override_timeout = api_timeout_seconds if index == 0 else None
                    timeout_seconds = override_timeout or provider.timeout_seconds or default_timeout
                    async with asyncio.timeout(timeout_seconds):
                        overrides: dict[str, Any] = {"quality": quality} if index == 0 and quality else {}
                        if index == 0 and provider.protocol == "imagifly":
                            overrides.update(steps=steps, negative_prompt=negative_prompt)
                        image, used = await generate_with_provider(
                            provider, prompt, size if index == 0 else "",
                            aspect if index == 0 else fallback_aspect, timeout_seconds,
                            **overrides,
                            **({"reference_images": reference_images, "operation": operation} if reference_images else {}),
                        )
            except (TimeoutError, aiohttp.ClientError, GenerateError) as exc:
                if isinstance(exc, GenerateError) and not (
                    exc.retryable or (not exc.content_rejected and exc.http_status in {401, 403, 404, 405})
                ):
                    raise
                if len(providers) == 1:
                    if isinstance(exc, TimeoutError) and provider.protocol != LEGACY_PROVIDER:
                        raise TimeoutError(f"API 生图超过 {timeout_seconds} 秒，请求已超时。") from exc
                    raise
                failure = describe_draw_failure(exc, secrets)
                name = sanitize_error_text(provider.name, secrets, hide_urls=True)
                logger.warning("绘图接口「%s」失败：%s", name, failure)
                failures.append(f"{name}：{failure}")
            else:
                return image, {**used, "provider": provider.name, "protocol": provider.protocol}
        raise GenerateError("所有可用绘图接口均未出图。 " + " ".join(failures))

    async def _generate_modelscope(
        self, prompt: str, size: str, steps: int, guidance: float, seed: int,
        negative_prompt: str, lora_names: str, *, settings: ModelSettings, retry: bool,
        lora_weights: dict[str, float] | None = None,
    ) -> tuple[str, dict]:
        model, api_url, api_key = settings.model, self.api_url, self.api_key
        secrets = self._secret_values()
        timeout_seconds = self.timeout_seconds

        try:
            seed_i = int(seed)
        except (TypeError, ValueError):
            seed_i = -1

        neg = (negative_prompt or "").strip() or settings.negative
        if len(neg) > NEGATIVE_PROMPT_MAX_LEN:
            logger.warning(
                "negative_prompt 超过 %d 字符（原长 %d），已截断",
                NEGATIVE_PROMPT_MAX_LEN, len(neg),
            )
            neg = neg[:NEGATIVE_PROMPT_MAX_LEN]

        # 与 seed 无关的参数先算好，重试时只换 seed，其他参数原样复用
        base = {
            "model": model,
            "size": normalize_size(size, settings.size, settings.size_min, settings.size_max),
            "steps": int(clamp_or_default(steps, settings.step_min, settings.step_max, settings.steps)),
            "guidance": round(
                clamp_or_default(guidance, settings.guid_min, settings.guid_max, settings.guidance), 2
            ),
            "negative_prompt": neg,
        }

        # LoRA：硬白名单——LLM 给的名称只与白名单匹配，匹配不上直接丢弃，
        # 列表外的 Model-Id 物理上进不了请求体。
        overrides = dict(lora_weights or {})
        requested = [
            s.strip()
            for s in str(lora_names or "").replace("，", ",").split(",")
            if s.strip()
        ]
        entries = self._load_lora_store().get("entries", []) if (requested or overrides) else []
        loras_dict, skipped = select_loras(requested, entries, model, weight_overrides=overrides)
        if skipped:
            logger.info("忽略不在白名单中的 LoRA：%s", skipped)
        # 魔搭 loras 格式：字符串表示单个 LoRA（权重 1.0）；要指定非 1.0 权重（含单个）
        # 或叠加多个 LoRA 时必须传 {Model-Id: 权重} 字典。单个 LoRA 权重保留在 0.4~1.0；
        # 多个 LoRA 已由 select_loras() 按比例归一化到总和 1.0（官方接口约束）。
        loras_payload: str | dict[str, float] | None = None
        if len(loras_dict) == 1 and next(iter(loras_dict.values())) == LORA_DEFAULT_WEIGHT:
            loras_payload = next(iter(loras_dict))
        elif loras_dict:
            loras_payload = loras_dict
        base["loras"] = list(loras_dict.keys())
        if loras_dict:
            base["lora_weights"] = dict(loras_dict)

        deadline = time.monotonic() + timeout_seconds
        # aiohttp 的 total 比自身 deadline 略大，保证插件自己的超时先触发（能给出友好提示）
        timeout = aiohttp.ClientTimeout(total=timeout_seconds + 15, sock_connect=30)

        # 显式钉了 seed（用户要复现某张图）就沿用，不偷偷换掉；
        # 没钉（seed=-1）时每次尝试都取新随机种子，避免同一个种子反复撞同一个失败。
        pinned_seed = seed_i if seed_i >= 0 else None

        max_attempts = GENERATE_MAX_ATTEMPTS if retry else 1
        for attempt in range(1, max_attempts + 1):
            used = dict(base)
            used["seed"] = (
                pinned_seed if pinned_seed is not None else random.randint(1, SEED_MAX)
            )

            payload = {
                "model": model,
                "prompt": prompt,
                "size": used["size"],
                "steps": used["steps"],
                "guidance": used["guidance"],
                "seed": used["seed"],
            }
            if used["negative_prompt"]:
                payload["negative_prompt"] = used["negative_prompt"]
            if loras_payload is not None:
                payload["loras"] = loras_payload

            logger.info(
                "出图 size=%s steps=%s guidance=%s seed=%s neg=%s loras=%s%s",
                used["size"], used["steps"], used["guidance"], used["seed"],
                "有" if used["negative_prompt"] else "无",
                used.get("lora_weights") or "无",
                f"｜第 {attempt}/{max_attempts} 次" if attempt > 1 else "",
            )

            try:
                async with aiohttp.ClientSession(timeout=timeout) as session:
                    url = await submit_and_wait(
                        session, api_url, api_key, payload, deadline, timeout_seconds,
                    )
            except TimeoutError:
                # 自己的 deadline 到了，或 aiohttp 整体超时：预算已花完，再试也只是再等一轮
                raise
            except aiohttp.ClientError as e:
                err = GenerateError(f"网络错误：{describe_draw_failure(e, secrets)}", retryable=True)
            except GenerateError as e:
                err = e
            else:
                if attempt > 1:
                    logger.info(
                        "第 %d 次尝试出图成功（seed=%s）",
                        attempt, used["seed"],
                    )
                return url, used

            if not err.retryable or attempt >= max_attempts:
                raise err

            remain = deadline - time.monotonic()
            if remain < RETRY_MIN_REMAINING:
                logger.warning(
                    "出图失败且剩余预算只剩 %.0f 秒，不再重试：%s",
                    remain, describe_draw_failure(err, secrets),
                )
                raise err

            logger.warning(
                "出图失败（第 %d/%d 次）：%s；%.1f 秒后%s重试",
                attempt, max_attempts, describe_draw_failure(err, secrets), RETRY_DELAY,
                "沿用指定 seed" if pinned_seed is not None else "换 seed",
            )
            await asyncio.sleep(RETRY_DELAY)

        raise GenerateError("出图失败：重试次数用尽")

    # ================================================================ LLM 工具
    def _unknown_model(self) -> str:
        return json.dumps({
            "ok": False, "reason": "unknown_model", "available_models": list(self.models),
            "instruction": "Choose a configured model ID and use only its own LoRAs.",
        }, ensure_ascii=False)

    def llm_modelscope_get_options(self, model: str = "") -> str:
        """不传模型时列出所有可选组合，指定模型时返回该模型的调参详情。"""
        if self.active_provider.protocol != LEGACY_PROVIDER:
            return json.dumps({"ok": False, "reason": "unsupported_api_options"})
        if not isinstance(model, str) or (model and model not in self.models):
            return self._unknown_model()
        common = {
            "ok": True,
            "default_model": self.model,
            "max_images_per_call": self.max_images_per_call,
            "max_loras_per_call": LORA_MAX_PER_CALL,
            "lora_weight_range": [LORA_MIN_WEIGHT, LORA_MAX_WEIGHT],
            "instruction": f"If the user requested an image, call {tool_schema.IMAGE_TOOL_NAME} "
                           "with a non-empty prompt, the chosen model and optionally its own LoRA aliases "
                           "(lora_names) and/or per-LoRA weights (lora_weights).",
        }
        if not model:
            return json.dumps({
                **common, "status": "models", "available_models": self._model_choices(weights=True),
            }, ensure_ascii=False)
        selected = self.models[model]
        return json.dumps({
            **common, "status": "options",
            "model": selected.model,
            "model_note": selected.note,
            "defaults": {"size": selected.size, "steps": selected.steps, "guidance": selected.guidance},
            "ranges": {"steps": [selected.step_min, selected.step_max],
                       "size": [selected.size_min, selected.size_max],
                       "guidance": [selected.guid_min, selected.guid_max]},
            "notes": selected.preset_notes,
            "available_loras": self._lora_options(self._usable_loras(model), weights=True),
        }, ensure_ascii=False)

    async def llm_modelscope_generate_image(
        self,
        event: AstrMessageEvent,
        prompt: str = "",
        aspect: str = "",
        steps: int | str = 0,
        guidance: float = 0,
        seed: int = -1,
        negative_prompt: str = "",
        lora_names: str = "",
        quality: str = "",
        count: int = 1,
        operation: str = "generate",
        reference_source: str = "auto",
        resolution_tier: str = "",
        model: str = "",
        lora_weights: Any = None,
    ) -> ToolExecResult:
        """执行框架托管的后台出图，将结果交回框架通知用户。"""
        is_modelscope = self.active_provider.protocol == LEGACY_PROVIDER
        if not is_modelscope and (model or lora_names or lora_weights):
            return json.dumps({"ok": False, "reason": "unsupported_api_options"})
        if is_modelscope and (not isinstance(model, str) or (model and model not in self.models)):
            return self._unknown_model()
        selected = self.models[model or self.model]
        prompt = str(prompt or "").strip()
        if not prompt:
            return json.dumps(
                {
                    "ok": False,
                    "reason": "empty_prompt",
                    # 没给画面描述，这次没画；让 LLM 把想画的内容说清楚再调用 llm_modelscope_generate_image
                    "instruction": (
                        "No scene description was given, so nothing was "
                        "drawn. Describe what to draw (subject, scene, "
                        "style) clearly, then call llm_modelscope_generate_image again."
                    ),
                },
                ensure_ascii=False,
            )
        if not self.active_provider.api_key:
            return json.dumps(
                {
                    "ok": False,
                    "reason": "missing_api_key",
                    "message": _MISSING_API_KEY,
                    "instruction": (
                        "Ask the user to configure an image API key in the plugin settings. "
                        "Retry only after it has been configured."
                    ),
                },
                ensure_ascii=False,
            )
        if type(count) is not int or not 1 <= count <= self.max_images_per_call:
            return json.dumps({
                "ok": False, "reason": "invalid_image_count",
                "message": f"单次出图张数必须是 1 到 {self.max_images_per_call} 的整数。",
                "max_images_per_call": self.max_images_per_call,
                "instruction": "Use the configured limit and ask the user before generating another batch.",
            }, ensure_ascii=False)
        session = await self._reference_session(event)
        references: tuple[ReferenceImage, ...] = ()
        if operation != "generate":
            if operation not in ("reference", "edit") or self.active_provider.protocol == LEGACY_PROVIDER:
                return json.dumps({
                    "ok": False, "reason": "invalid_image_operation",
                    "message": "参考图和图片修改需要使用 API 生图工具。",
                }, ensure_ascii=False)
            try:
                references = await self._chat_references(event, reference_source, session)
            except ValueError as exc:
                return json.dumps({"ok": False, "reason": "missing_or_invalid_reference", "message": str(exc)},
                                  ensure_ascii=False)

        # LoRA 白名单匹配放在耗时的出图之前、同步做一遍（纯本地读文件 + 字典
        # 查找，很快，不影响上面"出图后台化"的效果）。用 classify_lora_request()
        # 而不是 select_loras()：后者把"名字真不存在"和"名字合法但单次最多 3
        # 个、超限被挤掉"混在同一个 skipped 列表里——如果照搬给 LLM，超限也会
        # 被说成"不存在"，LLM 可能会误判成那几个名字本身有问题，换一批根本不
        # 在白名单里的名字再试，陷入死循环。只要有任何一类问题，就直接拒绝
        # 这次调用、不提交生成任务，按真实原因回告 LLM 自行纠正后再调用。
        weight_overrides, invalid_weights = parse_lora_weight_overrides(lora_weights)
        if invalid_weights and is_modelscope:
            return json.dumps(
                {
                    "ok": False,
                    "reason": "invalid_lora_weight",
                    "invalid_weights": invalid_weights,
                    "weight_range": [LORA_MIN_WEIGHT, LORA_MAX_WEIGHT],
                    "instruction": (
                        f"Each lora_weights weight must be a number between {LORA_MIN_WEIGHT} and "
                        f"{LORA_MAX_WEIGHT} (for example 0.8). Lower values are raised to "
                        f"{LORA_MIN_WEIGHT} automatically because lower weights may not take effect. "
                        "Draw was NOT executed. Call "
                        f"{tool_schema.IMAGE_TOOL_NAME} again with numeric weights."
                    ),
                },
                ensure_ascii=False,
            )
        requested_loras = [
            s.strip() for s in str(lora_names or "").replace("，", ",").split(",") if s.strip()
        ]
        for key in weight_overrides:
            if key.lower() not in {s.lower() for s in requested_loras}:
                requested_loras.append(key)
        if requested_loras and is_modelscope:
            entries = self._load_lora_store().get("entries", [])
            accepted, not_found, overflow = classify_lora_request(
                requested_loras, entries, selected.model
            )
            if not_found or overflow:
                usable = usable_loras(entries, selected.model)
                parts = []
                if not_found:
                    parts.append(
                        "These LoRA names do not exist for the current "
                        "model (renamed, removed, or bound to a different "
                        f"base model): {', '.join(not_found)}."
                    )
                if overflow:
                    parts.append(
                        f"These lora_names ARE valid but exceed the limit "
                        f"of {LORA_MAX_PER_CALL} per call, so they were not "
                        "used this time — not because they don't exist: "
                        f"{', '.join(overflow)}."
                    )
                parts.append("Draw was NOT executed.")
                parts.append(
                    f"Call llm_modelscope_generate_image again with at most {LORA_MAX_PER_CALL} "
                    "LoRAs total across lora_names and lora_weights, using only names from "
                    "available_loras above."
                    if usable
                    else "No LoRA is currently available for this model — "
                    "call llm_modelscope_generate_image again without lora_names."
                )
                return json.dumps(
                    {
                        "ok": False,
                        "reason": "lora_rejected",
                        "model": selected.model,
                        "invalid_loras": not_found,
                        "overflow_loras": overflow,
                        "accepted_loras": accepted,
                        "available_loras": [
                            {"alias": e.get("alias", ""), "note": e.get("note", "")} for e in usable
                        ],
                        "instruction": " ".join(parts),
                    },
                    ensure_ascii=False,
                )

        options: dict[str, Any] = {
            "aspect": aspect, "steps": steps, "guidance": guidance, "seed": seed,
            "negative_prompt": negative_prompt, "lora_names": lora_names,
        }
        if is_modelscope:
            options["modelscope_model"] = selected.model
            options["lora_weights"] = weight_overrides
        if quality:
            options["quality"] = quality
        if resolution_tier and self.active_provider.protocol == "imagifly":
            options["size"] = resolution_tier
        if references:
            options.update(reference_images=references, operation=operation)
        # 同一批次使用同一个开关值，避免生成多张时出现两种交付方式。
        view_images = self.llm_view_images
        results, images = [], []
        failure = ""
        for _ in range(count):
            secrets = self._secret_values()
            try:
                generated, used = await self._generate(prompt, **options)
            except asyncio.CancelledError:
                logger.info("后台出图任务已由 AstrBot 取消")
                raise
            except Exception as exc:  # noqa: BLE001
                logger.error("后台出图失败：%s", sanitize_error_text(exc, secrets, limit=500, hide_urls=True))
                failure = describe_draw_failure(exc, secrets)
                break
            result, image = await self._tool_image_result(
                event, prompt, generated, used, session, view_images=view_images,
            )
            results.append(result)
            if image is not None:
                images.append(image)

        if not results:
            return json.dumps({
                "ok": False, "status": "failed", "message": failure,
                "instruction": "Tell the user the image generation failed. Wait for a new request before retrying.",
            }, ensure_ascii=False)
        if count == 1:
            result = results[0]
        else:
            result = {
                "ok": True, "status": "partial" if failure else "succeeded",
                "requested_count": count, "generated_count": len(results), "images": results,
                "instruction": "Send images with an image_url, and deliver any attached image whose image_sent is false. "
                               "When image_sent is true, the corresponding image has already been delivered. "
                               "If generation stopped early, report the number of images completed.",
            }
            if not view_images:
                result["instruction"] = (
                    "The plugin handles image delivery. Report any delivery or generation failures. "
                    "Do not resend images or claim to have seen them."
                )
            if failure:
                result["message"] = failure
        summary = json.dumps(result, ensure_ascii=False)
        if not images:
            return summary
        return CallToolResult(content=[TextContent(type="text", text=summary), *images])

    async def _tool_image_result(self, event, prompt, generated, used, session, *, view_images):
        result = {
            "ok": True,
            "status": "succeeded",
            "loras": used.get("loras", []) if used.get("protocol", LEGACY_PROVIDER) == LEGACY_PROVIDER else [],
        }
        if self.show_params:
            result["parameters"] = used
            result["summary"] = format_params(used)
        if not view_images:
            # 关闭时连临时下载链接也不交给模型，魔搭的 URL 由插件直接发给用户。
            outgoing = Image.fromURL(generated) if isinstance(generated, str) else Image.fromBytes(generated[0])
            await self._send_tool_image(event, outgoing, result)
            result["image_attached"] = False
            result["instruction"] += " Do not resend the image or claim to have seen it."
            try:
                raw, mime = await download_image(generated) if isinstance(generated, str) else generated
            except (aiohttp.ClientError, TimeoutError, ValueError) as exc:
                logger.warning("下载工具生成的图片以保存历史失败：%s", describe_download_failure(exc))
                return result, None
            image = None
        elif isinstance(generated, str):
            result["image_url"] = generated
            result["instruction"] = "Send this image to the user using image_url. Generation is complete."
            try:
                image = await download_image_content(generated)
            except Exception as exc:  # noqa: BLE001
                detail = describe_download_failure(exc)
                logger.warning("出图成功，但无法附加画面供 LLM 查看：%s", detail)
                result["image_attached"] = False
                result["warning"] = (
                    "The image was generated, but its visual content could not be attached. "
                    f"Download error: {detail} "
                    "Use image_url to send it; do not claim to have inspected the image."
                )
                return result, None
            raw, mime = image.data, image.mimeType
        else:
            raw, mime = generated
            image = make_image_content(raw, mime)
            await self._send_tool_image(event, Image.fromBase64(image.data), result)
        result["image_attached"] = image is not None
        archive_id = await self.save_image_history(raw, mime, "tool", prompt, used)
        self._remember_reference(session, archive_id)
        return result, image

    @staticmethod
    async def _send_tool_image(event: AstrMessageEvent, outgoing: Image, result: dict) -> None:
        chain = MessageChain()
        if "summary" in result:
            chain.chain.append(Plain(result["summary"]))
        chain.chain.append(outgoing)
        try:
            await event.send(chain)
        except Exception as exc:  # noqa: BLE001
            logger.error("尝试发送生成的图片失败（%s）", type(exc).__name__)
            result["image_sent"] = False
            result["instruction"] = "Image generation succeeded, but delivery to the chat failed."
        else:
            result["image_sent"] = True
            result["instruction"] = "The image has already been delivered to the user. Do not resend the image itself; any text-only commentary must still be sent via send_message_to_user."

    # ================================================================ 命令模式
    @filter.command(COMMAND_NAME)
    async def generate_image_command(self, event: AstrMessageEvent):
        """命令模式出图。支持 -s 尺寸 / -n 步数 / -c 引导系数 / -d 种子 / --neg 负向词"""
        prompt, opts = parse_command(event.message_obj.message_str or "")

        if not prompt:
            yield event.plain_result(
                "用法：/mdi 提示词\n"
                "可选参数：-a 横版（比例，也可写 16:9 / 竖版 / 方形）、-s 832x1216（直接指定尺寸）、"
                "-n 30（步数）、-c 5.5（引导系数）、-d 123（种子）、--neg lowres,blurry\n"
                "例：/mdi -a 横版 -n 30 a girl with silver hair, cinematic light"
            )
            return

        secrets = self._secret_values()
        try:
            generated, used = await self._generate(prompt, **opts)
        except asyncio.CancelledError:
            logger.warning("命令出图被取消（多为工具超时）")
            raise
        except Exception as e:  # noqa: BLE001
            logger.error("命令出图失败：%s", sanitize_error_text(e, secrets, limit=500, hide_urls=True))
            yield event.plain_result(f"出图失败：{describe_draw_failure(e, secrets)}")
            return

        session = await self._reference_session(event)
        if not isinstance(generated, str):
            raw, mime = generated
            archive_id = await self.save_image_history(raw, mime, "command", prompt, used)
            self._remember_reference(session, archive_id)
            yield event.chain_result(
                [Plain(f"提示词：{prompt}\n{format_params(used)}"), Image.fromBytes(raw)]
            )
            return
        yield event.chain_result(
            [Plain(f"提示词：{prompt}\n{format_params(used)}"), Image.fromURL(generated)]
        )
        try:
            raw, mime = await download_image(generated)
        except (aiohttp.ClientError, TimeoutError, ValueError) as exc:
            logger.warning("下载命令生成的图片以保存历史失败：%s", describe_download_failure(exc))
        else:
            archive_id = await self.save_image_history(raw, mime, "command", prompt, used)
            self._remember_reference(session, archive_id)
