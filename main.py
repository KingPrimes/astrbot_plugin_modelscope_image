"""魔搭文生图插件的 AstrBot 入口。"""

from __future__ import annotations

import asyncio
import json
import random
import time
from collections import deque
from typing import TYPE_CHECKING, Any
from uuid import uuid4

import aiohttp
from astrbot.api import logger
from astrbot.api.event import AstrMessageEvent, MessageChain, filter
from astrbot.api.message_components import Image, Plain
from astrbot.api.provider import ProviderRequest
from astrbot.api.star import Context, Star
from astrbot.core.utils.astrbot_path import get_astrbot_data_path

from .core import tool_schema
from .core.cmd_parser import COMMAND_NAME, parse_command
from .core.constants import (
    DEFAULT_GUIDANCE,
    DEFAULT_STEPS,
    GENERATE_MAX_ATTEMPTS,
    GUID_MAX,
    GUID_MIN,
    LORA_MAX_PER_CALL,
    MODEL_ID_RE,
    NEGATIVE_PROMPT_MAX_LEN,
    PROMPT_MAX_LEN,
    RETRY_DELAY,
    RETRY_MIN_REMAINING,
    SEED_MAX,
    SIZE_MAX,
    SIZE_MIN,
    STEP_MAX,
    STEP_MIN,
)
from .core.lora_store import (
    classify_lora_request,
    load_lora_store,
    lora_store_path,
    save_lora_store,
    select_loras,
    usable_loras,
)
from .core.ms_client import GenerateError, describe_draw_failure, submit_and_wait
from .core.param_utils import (
    clamp_or_default,
    format_params,
    normalize_size,
    parse_aspect,
    parse_model_preset,
    parse_range,
)

if TYPE_CHECKING:
    from .core.web_api import ImageWebApi

_DRAW_CONVERSATION_ID = "modelscope_draw_conversation_id"
_DRAW_FAILURE_CONTEXT_SECONDS = 10 * 60
_DRAW_FAILURE_REPLY_TIMEOUT = 10
_MISSING_API_KEY = "尚未配置魔搭 API 密钥，请在插件配置中填写并保存。"
_LEGACY_PRESET_NOTES = (
    "WAI-illustrious 系列是 SDXL 动漫底模。guidance 建议 4-7，低于 4 容易跑偏、高于 8 画面发硬；"
    "steps 20-35 足够，超过 40 收益很小。竖版人像 832x1216、横版 1216x832、半身特写 1024x1024。"
    "提示词建议英文，质量词用 masterpiece, best quality。采样方法该接口不支持调整。"
)


class ModelScopeImagePlugin(Star):
    def __init__(self, context: Context, config: dict):
        super().__init__(context)
        # 保留原始配置对象，页面保存配置时要写回它
        self.config = config
        self._update_legacy_defaults(config)
        self._load_config(config)

        # 后台出图任务的强引用集合，防止 asyncio.Task 在 pending 状态被 GC 回收
        self._bg_tasks: set[asyncio.Task[None]] = set()
        self._draw_failures: deque[tuple[tuple[str, str, str], str, str, float]] = deque(maxlen=64)

        # 把推荐参数注入到已注册的 draw 工具描述（失败不影响出图）
        self._patch_tool_schema()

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
        self.api_key = str(config.get("api_key") or "").strip()
        self.model = str(config.get("model") or "").strip()
        self.api_url = str(
            config.get("api_url") or "https://api-inference.modelscope.cn/"
        ).rstrip("/") + "/"
        self.show_params = bool(config.get("show_params", True))

        # 单次出图的时间预算（秒）。draw 工具在后台任务里跑出图，不占用
        # agent_runner.config.misc.tool_call_timeout 的计时窗口，所以这里不必再
        # 小于那个值；到点就主动退出、给友好提示，而不是让请求无限挂着。
        self.timeout_seconds = int(
            clamp_or_default(config.get("timeout_seconds"), 30, 3600, 280)
        )

        if not self.model:
            raise ValueError("绘图模型必须配置")
        if not MODEL_ID_RE.match(self.model):
            raise ValueError(f"绘图模型 ID 格式不对（应为 作者/名称）：{self.model!r}")

        # ---- 步数区间：不同模型上限不同，默认按 50 兜底 ----
        step_lo, step_hi = parse_range(
            config.get("steps_range"), (STEP_MIN, STEP_MAX), integer=True
        )
        self.step_min: int = max(1, int(step_lo))
        self.step_max: int = max(self.step_min, int(step_hi))

        # ---- 尺寸区间：官方按模型家族区分上限（SD系列/FLUX/Qwen-Image/...），
        # 做成可配置，默认沿用 SD 系列的 64-2048 ----
        size_lo, size_hi = parse_range(
            config.get("size_range"), (SIZE_MIN, SIZE_MAX), integer=True
        )
        self.size_min: int = max(1, int(size_lo))
        self.size_max: int = max(self.size_min, int(size_hi))

        # ---- 引导系数区间 ----
        guid_lo, guid_hi = parse_range(config.get("guidance_range"), (GUID_MIN, GUID_MAX))
        self.guid_min: float = max(0.1, guid_lo)
        self.guid_max: float = max(self.guid_min, guid_hi)

        # ---- 尺寸：配置默认值 → 推荐参数覆盖 ----
        self.default_size = self._norm_size(config.get("size"), "1024x1024")

        # ---- 模型推荐参数 ----
        preset_vals, self.preset_notes = parse_model_preset(config.get("model_preset", ""))
        self.p_size = self._norm_size(preset_vals.get("size"), self.default_size)
        self.p_steps = int(
            clamp_or_default(
                preset_vals.get("steps"), self.step_min, self.step_max,
                max(self.step_min, min(DEFAULT_STEPS, self.step_max)),
            )
        )
        self.p_guidance = clamp_or_default(
            preset_vals.get("guidance"), self.guid_min, self.guid_max,
            max(self.guid_min, min(DEFAULT_GUIDANCE, self.guid_max)),
        )
        self.p_negative = str(
            preset_vals.get("negative_prompt")
            or config.get("default_negative_prompt")
            or ""
        ).strip()

        logger.info(
            "模型=%s｜默认 %s(%s-%s)｜%s步(%s-%s)｜CFG %.1f(%s-%s)｜负向词 %s 个字符",
            self.model, self.p_size, self.size_min, self.size_max,
            self.p_steps, self.step_min, self.step_max,
            self.p_guidance, self.guid_min, self.guid_max, len(self.p_negative),
        )

    # ================================================================ 工具描述
    def _patch_tool_schema(self) -> None:
        tool_schema.patch_draw_tool(self, self._usable_loras())

    # ================================================================== 归一化
    def _parse_aspect(self, raw: Any) -> str:
        return parse_aspect(raw)

    def _norm_size(self, raw: Any, fallback: str = "1024x1024") -> str:
        return normalize_size(raw, fallback, self.size_min, self.size_max)

    # ---------------------------------------------------------------- LoRA 白名单
    def _lora_store_path(self):
        return lora_store_path(get_astrbot_data_path())

    def _load_lora_store(self) -> dict:
        return load_lora_store(self._lora_store_path())

    def _save_lora_store(self, data: dict) -> None:
        save_lora_store(self._lora_store_path(), data)

    def _usable_loras(self) -> list[dict]:
        """当前绘图模型可用的白名单条目（enabled 且 base_model 匹配）。"""
        return usable_loras(self._load_lora_store().get("entries", []), self.model)

    # ==================================================================== 出图
    async def _generate(
        self,
        prompt: str,
        size: str = "",
        steps: int = 0,
        guidance: float = 0,
        seed: int = -1,
        negative_prompt: str = "",
        lora_names: str = "",
    ) -> tuple[str, dict]:
        """统一出图入口。返回 (图片URL, 实际使用的参数)。"""
        prompt = (prompt or "").strip()
        if not prompt:
            raise ValueError("提示词不能为空")
        if len(prompt) > PROMPT_MAX_LEN:
            raise ValueError(
                f"提示词长度 {len(prompt)} 字符，超过接口上限 {PROMPT_MAX_LEN}，请精简后再试"
            )
        if not self.api_key:
            raise ValueError(_MISSING_API_KEY)
        model, api_url, api_key = self.model, self.api_url, self.api_key
        timeout_seconds = self.timeout_seconds

        try:
            seed_i = int(seed)
        except (TypeError, ValueError):
            seed_i = -1

        neg = (negative_prompt or "").strip() or self.p_negative
        if len(neg) > NEGATIVE_PROMPT_MAX_LEN:
            logger.warning(
                "negative_prompt 超过 %d 字符（原长 %d），已截断",
                NEGATIVE_PROMPT_MAX_LEN, len(neg),
            )
            neg = neg[:NEGATIVE_PROMPT_MAX_LEN]

        # 与 seed 无关的参数先算好，重试时只换 seed，其他参数原样复用
        base = {
            "model": model,
            "size": self._norm_size(size, self.p_size),
            "steps": int(clamp_or_default(steps, self.step_min, self.step_max, self.p_steps)),
            "guidance": round(
                clamp_or_default(guidance, self.guid_min, self.guid_max, self.p_guidance), 2
            ),
            "negative_prompt": neg,
        }

        # LoRA：硬白名单——LLM 给的名称只与白名单匹配，匹配不上直接丢弃，
        # 列表外的 Model-Id 物理上进不了请求体。
        requested = [
            s.strip()
            for s in str(lora_names or "").replace("，", ",").split(",")
            if s.strip()
        ]
        loras_dict, skipped = select_loras(
            requested, self._load_lora_store().get("entries", []), model
        )
        if skipped:
            logger.info("忽略不在白名单中的 LoRA：%s", skipped)
        # 官方格式：单个 = 字符串；多个 = {Model-Id: 权重}，和=1.0
        loras_payload = (
            (next(iter(loras_dict)) if len(loras_dict) == 1 else loras_dict)
            if loras_dict
            else None
        )
        base["loras"] = list(loras_dict.keys())

        deadline = time.monotonic() + timeout_seconds
        # aiohttp 的 total 比自身 deadline 略大，保证插件自己的超时先触发（能给出友好提示）
        timeout = aiohttp.ClientTimeout(total=timeout_seconds + 15, sock_connect=30)

        # 显式钉了 seed（用户要复现某张图）就沿用，不偷偷换掉；
        # 没钉（seed=-1）时每次尝试都取新随机种子，避免同一个种子反复撞同一个失败。
        pinned_seed = seed_i if seed_i >= 0 else None

        for attempt in range(1, GENERATE_MAX_ATTEMPTS + 1):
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
                used["loras"] or "无",
                f"｜第 {attempt}/{GENERATE_MAX_ATTEMPTS} 次" if attempt > 1 else "",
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
                err = GenerateError(f"网络错误：{e}", retryable=True)
            except GenerateError as e:
                err = e
            else:
                if attempt > 1:
                    logger.info(
                        "第 %d 次尝试出图成功（seed=%s）",
                        attempt, used["seed"],
                    )
                return url, used

            if not err.retryable or attempt >= GENERATE_MAX_ATTEMPTS:
                raise err

            remain = deadline - time.monotonic()
            if remain < RETRY_MIN_REMAINING:
                logger.warning(
                    "出图失败且剩余预算只剩 %.0f 秒，不再重试：%s",
                    remain, err,
                )
                raise err

            logger.warning(
                "出图失败（第 %d/%d 次）：%s；%.1f 秒后%s重试",
                attempt, GENERATE_MAX_ATTEMPTS, err, RETRY_DELAY,
                "沿用指定 seed" if pinned_seed is not None else "换 seed",
            )
            await asyncio.sleep(RETRY_DELAY)

        raise GenerateError("出图失败：重试次数用尽")

    # ============================================================ 后台出图与投递
    def _track_background_task(self, event: AstrMessageEvent, task: asyncio.Task[None]) -> None:
        """登记后台出图任务：先保证不被 GC 提前回收，再尽量接入框架的会话生命周期
        管理（/stop、/reset、平台卸载时会一并取消在后台跑的出图任务）。接入失败
        （内部接口变动）不影响出图本身，只是少了"被动取消"这一层。
        """
        self._bg_tasks.add(task)
        task.add_done_callback(self._bg_tasks.discard)
        try:
            from astrbot.core.utils.active_event_registry import active_event_registry

            active_event_registry.register_background_task(event, task)
        except Exception as e:  # noqa: BLE001 - 依赖内部结构，失败不影响出图
            logger.debug(
                "接入 active_event_registry 失败（不影响出图）：%s", e
            )

    @filter.on_llm_request()
    async def _include_draw_failures(self, event: AstrMessageEvent, req: ProviderRequest) -> None:
        if not req.conversation:
            return
        conversation_id = req.conversation.cid
        event.set_extra(_DRAW_CONVERSATION_ID, conversation_id)
        scope = (event.unified_msg_origin, conversation_id, event.get_sender_id())
        if not self._draw_failures:
            return
        if req.conversation.history in (None, "", "[]"):
            # /reset 会清空历史，但复用原对话 ID。
            self._draw_failures = deque(
                (failure for failure in self._draw_failures if failure[0][:2] != scope[:2]),
                maxlen=self._draw_failures.maxlen,
            )
            return
        now = time.monotonic()
        failures = [
            {"task_id": task_id, "status": "failed", "reason": reason}
            for owner, task_id, reason, expires_at in reversed(self._draw_failures)
            if owner == scope and expires_at > now
        ][:5]
        if failures:
            details = json.dumps(failures, ensure_ascii=False)
            req.system_prompt = (
                f"{req.system_prompt or ''}\n"
                "Recent draw task failures for this conversation. These tasks have ended. "
                "Use this status if relevant and wait for a new user request before retrying.\n"
                f"{details}"
            )

    async def _notify_draw_failure(self, event: AstrMessageEvent, reason: str) -> None:
        message = reason
        try:
            async with asyncio.timeout(_DRAW_FAILURE_REPLY_TIMEOUT):
                provider_id = event.get_extra("selected_provider")
                if not isinstance(provider_id, str) or not provider_id:
                    provider_id = await self.context.get_current_chat_provider_id(
                        event.unified_msg_origin
                    )
                reply = await self.context.llm_generate(
                    chat_provider_id=provider_id,
                    prompt=reason,
                    system_prompt=(
                        "The background image generation requested by the user failed. "
                        "Write a brief notification in Simplified Chinese using the supplied reason. "
                        "Say that the task has ended and no image was produced. "
                        "Do not expose technical details or claim that the task will retry."
                    ),
                )
                message = (reply.completion_text or "").strip() or reason
        except Exception as exc:  # noqa: BLE001
            logger.warning("生成出图失败通知的文案失败：%s", exc)

        try:
            await event.send(MessageChain().message(message))
        except Exception as exc:  # noqa: BLE001
            logger.error("出图失败的通知发送失败：%s", exc)

    async def _generate_and_deliver(
        self,
        event: AstrMessageEvent,
        prompt: str,
        size: str,
        steps: int,
        guidance: float,
        seed: int,
        negative_prompt: str,
        lora_names: str,
        *,
        task_id: str,
        conversation_id: str | None,
    ) -> None:
        """在会话锁外执行出图和结果通知。"""
        try:
            url, used = await self._generate(
                prompt,
                size=size,
                steps=steps,
                guidance=guidance,
                seed=seed,
                negative_prompt=negative_prompt,
                lora_names=lora_names,
            )
        except asyncio.CancelledError:
            # 会话被 /stop 或 /reset 时框架会取消这个任务，正常现象，不是出图失败
            logger.info("后台出图任务被取消（会话已 /stop 或 /reset）")
            raise
        except Exception as e:  # noqa: BLE001
            logger.error("后台出图失败：%s", e)
            reason = describe_draw_failure(e)
            if conversation_id:
                scope = (event.unified_msg_origin, conversation_id, event.get_sender_id())
                expires_at = time.monotonic() + _DRAW_FAILURE_CONTEXT_SECONDS
                self._draw_failures.append((scope, task_id, reason, expires_at))
            await self._notify_draw_failure(event, reason)
            return

        chain = []
        if self.show_params:
            chain.append(Plain(format_params(used)))
        chain.append(Image.fromURL(url))
        try:
            msg = MessageChain()
            msg.chain.extend(chain)
            await event.send(msg)
        except Exception as e:  # noqa: BLE001
            logger.error("图片发送失败：%s", e)

    # ================================================================ LLM 工具
    # 注意：这里的 docstring 只是注册时的初值（真正发给 LLM 的描述/参数说明会在
    # __init__ 里被 _patch_tool_schema() 用模型推荐参数覆盖，见 core/tool_schema.py）。
    # docstring 本身也写成英文：万一覆盖失败，LLM 兜底看到的还是英文而不是中文。
    @filter.llm_tool(name="draw")
    async def draw(
        self,
        event: AstrMessageEvent,
        prompt: str = "",
        aspect: str = "",
        steps: int = 0,
        guidance: float = 0,
        seed: int = -1,
        negative_prompt: str = "",
        lora_names: str = "",
    ):
        '''Generate an image from a scene description and send it to the user.
        prompt is required; omit the other parameters to use the current
        model's recommended values. This tool queues a background task and returns
        immediately. The image or a failure notification will arrive separately.

        Args:
            prompt(string): Scene description, preferably in English — cover subject, scene, style, lighting, and quality. Required
            aspect(string): Aspect ratio, chosen by content: portrait (solo character portrait/full body/half body), landscape (scenery/multiple subjects side by side/horizontal scene), square (avatar/icon/close-up). Or write a ratio directly, e.g. 9:16, 16:9, 3:4, 4:3, 1:1. Leave empty to use the recommended ratio
            steps(int): Sampling steps. Pass 0 to use the recommended value
            guidance(float): Prompt guidance scale (CFG). Pass 0 to use the recommended value
            seed(int): Random seed. Pass -1 for a new random seed each time
            negative_prompt(string): Negative prompt. Leave empty to use the default
            lora_names(string): Available LoRA style names, comma-separated, up to 3. Leave empty to use no LoRA. See the tool description for the current list — names outside it are invalid
        '''
        prompt = str(prompt or "").strip()
        if not prompt:
            return json.dumps(
                {
                    "ok": False,
                    "reason": "empty_prompt",
                    # 没给画面描述，这次没画；让 LLM 把想画的内容说清楚再调用 draw
                    "instruction": (
                        "No scene description was given, so nothing was "
                        "drawn. Describe what to draw (subject, scene, "
                        "style) clearly, then call draw again."
                    ),
                },
                ensure_ascii=False,
            )
        if not self.api_key:
            return json.dumps(
                {
                    "ok": False,
                    "reason": "missing_api_key",
                    "message": _MISSING_API_KEY,
                    "instruction": (
                        "Ask the user to configure the ModelScope API key in the plugin settings. "
                        "Retry only after it has been configured."
                    ),
                },
                ensure_ascii=False,
            )

        # LoRA 白名单匹配放在耗时的出图之前、同步做一遍（纯本地读文件 + 字典
        # 查找，很快，不影响上面"出图后台化"的效果）。用 classify_lora_request()
        # 而不是 select_loras()：后者把"名字真不存在"和"名字合法但单次最多 3
        # 个、超限被挤掉"混在同一个 skipped 列表里——如果照搬给 LLM，超限也会
        # 被说成"不存在"，LLM 可能会误判成那几个名字本身有问题，换一批根本不
        # 在白名单里的名字再试，陷入死循环。只要有任何一类问题，就直接拒绝
        # 这次调用、不提交生成任务，按真实原因回告 LLM 自行纠正后再调用。
        requested_loras = [
            s.strip()
            for s in str(lora_names or "").replace("，", ",").split(",")
            if s.strip()
        ]
        loras_matched: list[str] = []
        if requested_loras:
            accepted, not_found, overflow = classify_lora_request(
                requested_loras, self._load_lora_store().get("entries", []), self.model
            )
            if not_found or overflow:
                usable = self._usable_loras()
                parts = []
                if not_found:
                    parts.append(
                        "These lora_names do not exist for the current "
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
                    f"Call draw again with at most {LORA_MAX_PER_CALL} "
                    "lora_names, using only names from available_loras "
                    "above."
                    if usable
                    else "No LoRA is currently available for this model — "
                    "call draw again without lora_names."
                )
                return json.dumps(
                    {
                        "ok": False,
                        "reason": "lora_rejected",
                        "invalid_loras": not_found,
                        "overflow_loras": overflow,
                        "accepted_loras": accepted,
                        "available_loras": [
                            {"alias": e.get("alias", ""), "note": e.get("note", "")}
                            for e in usable
                        ],
                        "instruction": " ".join(parts),
                    },
                    ensure_ascii=False,
                )
            loras_matched = accepted

        task_id = uuid4().hex
        task = asyncio.create_task(
            self._generate_and_deliver(
                event,
                prompt,
                size=self._parse_aspect(aspect),
                steps=steps,
                guidance=guidance,
                seed=seed,
                negative_prompt=negative_prompt,
                lora_names=lora_names,
                task_id=task_id,
                conversation_id=event.get_extra(_DRAW_CONVERSATION_ID),
            )
        )
        self._track_background_task(event, task)

        return json.dumps(
            {
                "ok": True,
                "status": "queued",
                "task_id": task_id,
                "loras": loras_matched,
                "instruction": (
                    "You can tell the user the draw request has been queued. End this turn "
                    "without waiting or repeating the call. The image or a failure "
                    "notification will arrive separately."
                ),
            },
            ensure_ascii=False,
        )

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

        # 命令里的 -a 是比例说法，_generate 只认具体尺寸，这里换算一次
        if "aspect" in opts:
            opts["size"] = self._parse_aspect(opts.pop("aspect"))

        try:
            url, used = await self._generate(prompt, **opts)
        except asyncio.CancelledError:
            logger.warning("命令出图被取消（多为工具超时）")
            raise
        except Exception as e:  # noqa: BLE001
            logger.error("命令出图失败：%s", e)
            yield event.plain_result(f"出图失败：{e}")
            return

        yield event.chain_result(
            [Plain(f"提示词：{prompt}\n{format_params(used)}"), Image.fromURL(url)]
        )
