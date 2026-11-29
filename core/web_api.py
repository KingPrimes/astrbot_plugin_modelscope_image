"""astrbot_plugin_modelscope_image 插件页面（配置 + 试画）的后端 API。

路由   /{插件名}/page/xxx
读请求 await request.json(default={})
前端   window.AstrBotPluginView 这个 Bridge

本插件不在运行期读 self.config，而是在 __init__ 里把配置**解析成实例属性**
（self.model / self.step_min / self.p_steps ...）。所以保存配置后必须重新调
一次 _load_config()，否则新值不生效。
"""

from __future__ import annotations

import asyncio
import base64
import time

import aiohttp
from astrbot.api.web import request

from . import logger
from .constants import (
    LORA_MAX_ENTRIES,
    LORA_MAX_PER_CALL,
    MAX_IMAGE_BYTES,
    MODEL_ID_RE,
    PLUGIN_NAME,
)

PAGE_API_PREFIX = f"/{PLUGIN_NAME}/page"

_TRUE_WORDS = {"1", "true", "yes", "on", "是", "开"}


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


def _sniff_mime(raw: bytes, fallback: str = "image/png") -> str:
    if raw[:3] == b"\xff\xd8\xff":
        return "image/jpeg"
    if raw[:8] == b"\x89PNG\r\n\x1a\n":
        return "image/png"
    if raw[:4] == b"RIFF" and raw[8:12] == b"WEBP":
        return "image/webp"
    return fallback or "image/png"


class ImageWebApi:
    """插件页面的三个接口。"""

    # 页面允许改的键。只认这些，避免页面往配置里塞任意字段
    _EDITABLE: dict[str, type] = {
        "api_url": str,
        "model": str,
        "size": str,
        "steps_range": str,
        "size_range": str,
        "guidance_range": str,
        "model_preset": str,
        "default_negative_prompt": str,
        "timeout_seconds": int,
        "show_params": bool,
    }

    def __init__(self, plugin) -> None:
        self.plugin = plugin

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
            f"{PAGE_API_PREFIX}/loras",
            self.get_loras,
            ["GET"],
            "文生图页面：读取当前模型的 LoRA 白名单",
        )
        register(
            f"{PAGE_API_PREFIX}/loras",
            self.save_loras,
            ["POST"],
            "文生图页面：全量保存 LoRA 白名单并刷新工具描述",
        )
        register(
            f"{PAGE_API_PREFIX}/loras/search",
            self.search_loras,
            ["POST"],
            "文生图页面：按关键词搜索魔搭上的 LoRA 模型（尽力而为）",
        )

    # ── GET config ───────────────────────────────────────

    async def get_config(self) -> dict:
        p = self.plugin
        cfg = p.config if isinstance(p.config, dict) else {}
        key = str(cfg.get("api_key") or "").strip()
        return _ok(
            {
                "api_url": str(cfg.get("api_url") or ""),
                "api_key_masked": _mask_key(key),
                "has_key": bool(key),
                "model": str(cfg.get("model") or ""),
                "size": str(cfg.get("size") or ""),
                "steps_range": str(cfg.get("steps_range") or ""),
                "size_range": str(cfg.get("size_range") or ""),
                "guidance_range": str(cfg.get("guidance_range") or ""),
                "model_preset": str(cfg.get("model_preset") or ""),
                "default_negative_prompt": str(cfg.get("default_negative_prompt") or ""),
                "timeout_seconds": int(cfg.get("timeout_seconds") or 280),
                "show_params": bool(cfg.get("show_params", True)),
                # 解析后的实际生效值，方便对照
                "effective": {
                    "model": p.model,
                    "default_size": p.default_size,
                    "preset_size": p.p_size,
                    "preset_steps": p.p_steps,
                    "step_range": [p.step_min, p.step_max],
                    "size_range": [p.size_min, p.size_max],
                    "preset_guidance": p.p_guidance,
                    "guidance_range": [p.guid_min, p.guid_max],
                    "negative_len": len(p.p_negative),
                    "negative_prompt": p.p_negative,
                },
            }
        )

    # ── POST config ──────────────────────────────────────

    async def save_config(self) -> dict:
        data = await request.json(default={}) or {}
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

        # 密钥：留空或回传打码值都表示不改
        new_key = str(data.get("api_key", "") or "").strip()
        if new_key and "****" not in new_key:
            updated["api_key"] = new_key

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
            return _err(f"保存失败：{exc}")

        # 关键：本插件把配置解析成实例属性，必须重新解析才能生效
        try:
            p._load_config(p.config)
            p._patch_tool_schema()
        except Exception as exc:
            logger.error("重新加载配置失败：%s", exc)
            return _err(f"配置已写入，但重新加载失败：{exc}")

        logger.info("页面配置已保存并生效：%s", ", ".join(updated.keys()))
        return _ok({"saved": list(updated.keys())})

    # ── POST generate ────────────────────────────────────

    async def generate(self) -> dict:
        p = self.plugin
        data = await request.json(default={}) or {}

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
        try:
            url, used = await p._generate(
                prompt,
                size=str(data.get("size", "") or "").strip(),
                steps=_int(data.get("steps"), 0),
                guidance=_float(data.get("guidance"), 0.0),
                seed=_int(data.get("seed"), -1),
                negative_prompt=str(data.get("negative_prompt", "") or "").strip(),
                lora_names=str(data.get("lora_names", "") or "").strip(),
            )
        except asyncio.CancelledError:
            logger.warning("页面出图被取消")
            raise
        except Exception as exc:  # noqa: BLE001 任何失败都要回给页面
            logger.error("页面出图失败：%s", exc)
            return _err(str(exc))

        # 魔搭返回的是临时地址，浏览器直接引用可能失效或被盗链挡，
        # 由服务端下载后转 base64 更稳
        try:
            timeout = aiohttp.ClientTimeout(total=60, sock_connect=15)
            async with (
                aiohttp.ClientSession(timeout=timeout) as session,
                session.get(url) as resp,
            ):
                if resp.status >= 400:
                    return _err(
                        f"图片下载失败：HTTP {resp.status}", params=used, source_url=url
                    )
                raw = await resp.read()
        except Exception as exc:  # noqa: BLE001
            logger.error("下载图片失败：%s", exc)
            return _err(f"图片下载异常：{exc}", params=used, source_url=url)

        if not raw:
            return _err("图片是空的", params=used, source_url=url)
        if len(raw) > MAX_IMAGE_BYTES:
            return _err(
                f"图片 {len(raw) / 1024 / 1024:.1f}MB，超过页面能承受的上限",
                params=used,
                source_url=url,
            )

        elapsed = int((time.monotonic() - started) * 1000)
        logger.info(
            "页面出图成功 耗时=%dms 大小=%d字节 seed=%s",
            elapsed,
            len(raw),
            used.get("seed"),
        )
        return _ok(
            {
                "image_b64": base64.b64encode(raw).decode("ascii"),
                "mime": _sniff_mime(raw),
                "bytes": len(raw),
                "elapsed_ms": elapsed,
                "params": used,
                "source_url": url,
            }
        )

    # ── LoRA 白名单 ──────────────────────────────────────

    async def get_loras(self) -> dict:
        p = self.plugin
        store = p._load_lora_store()
        return _ok(
            {
                "model": p.model,
                "max_entries": LORA_MAX_ENTRIES,
                "max_per_call": LORA_MAX_PER_CALL,
                "entries": store.get("entries", []),
            }
        )

    async def save_loras(self) -> dict:
        p = self.plugin
        data = await request.json(default={}) or {}
        entries = data.get("entries")
        if not isinstance(entries, list):
            return _err("entries 必须是数组")
        if len(entries) > LORA_MAX_ENTRIES:
            return _err(f"白名单最多 {LORA_MAX_ENTRIES} 条")

        seen_alias: set[str] = set()
        seen_id: set[str] = set()
        cleaned: list[dict] = []
        for e in entries:
            if not isinstance(e, dict):
                return _err("entries 项必须是对象")
            model_id = str(e.get("model_id") or "").strip()
            alias = str(e.get("alias") or "").strip()
            base = str(
                e.get("base_model") or self.plugin.model or ""
            ).strip()
            if not MODEL_ID_RE.match(model_id):
                return _err(f"LoRA Model-Id 格式不合法（应为 作者/名称）：{model_id!r}")
            if not alias:
                return _err(f"{model_id} 缺少 alias（给 AI 看的风格短名）")
            try:
                weight = float(e.get("default_weight", 1.0))
            except (TypeError, ValueError):
                return _err(f"权重必须是数字：{e.get('default_weight')!r}")
            weight = min(1.0, max(0.05, round(weight, 2)))

            alias_l = alias.lower()
            id_l = model_id.lower()
            if alias_l in seen_alias or id_l in seen_id or alias_l == id_l:
                return _err(f"alias 或 Model-Id 重复：{alias} / {model_id}")
            seen_alias.add(alias_l)
            seen_id.add(id_l)

            cleaned.append(
                {
                    "model_id": model_id,
                    "alias": alias[:16],
                    "base_model": base,
                    "default_weight": weight,
                    "note": str(e.get("note") or "")[:50],
                    "enabled": bool(e.get("enabled", True)),
                }
            )

        p._save_lora_store({"version": 1, "entries": cleaned})

        # 白名单变了 → draw 工具描述要重新注入
        try:
            p._patch_tool_schema()
        except Exception as exc:  # noqa: BLE001
            logger.warning("保存 LoRA 后刷新工具描述失败：%s", exc)

        logger.info(
            "LoRA 白名单已保存：%d 条（模型 %s）", len(cleaned), p.model
        )
        return _ok({"entries": cleaned})

    async def search_loras(self) -> dict:
        """在魔搭上按关键词搜索 LoRA 模型（尽力而为）。

        使用魔搭模型库的搜索接口：
            PUT https://modelscope.cn/api/v1/dolphin/models
            body: {"PageSize":20,"PageNumber":1,"SortBy":"Default","Target":"",
                    "SingleCriterion":[],"Name":<关键词>,"Criterion":[]}
            响应路径：Data.Model.Models（是两层嵌套，不是 Data.Model 直接当列表）
        接口是官网内部实现，失败时引导管理员手动填 Model-Id。
        """
        data = await request.json(default={}) or {}
        query = str(data.get("query") or "").strip()
        if not query:
            return _err("请输入搜索关键词")

        url = "https://modelscope.cn/api/v1/dolphin/models"
        payload = {
            "PageSize": 20,
            "PageNumber": 1,
            "SortBy": "Default",
            "Target": "",
            "SingleCriterion": [],
            "Name": query,
            "Criterion": [],
        }
        timeout = aiohttp.ClientTimeout(total=15)
        try:
            async with (
                aiohttp.ClientSession(timeout=timeout) as session,
                session.put(
                    url, json=payload, headers={"Accept": "application/json"}
                ) as resp,
            ):
                if resp.status != 200:
                    return _err(
                        f"魔搭搜索暂不可用（HTTP {resp.status}）。"
                        "请在魔搭网页找到 LoRA 的 Model-Id 后用「手动添加」。"
                    )
                body = await resp.json()
        except Exception as exc:  # noqa: BLE001
            logger.warning("LoRA 搜索请求失败：%s", exc)
            return _err(
                f"魔搭搜索暂不可用（{type(exc).__name__}: {exc}）。"
                "请在魔搭网页找到 LoRA 的 Model-Id 后用「手动添加」。"
            )

        models = ((body.get("Data") or {}).get("Model") or {}).get("Models")
        if not isinstance(models, list):
            return _err(
                "魔搭搜索返回的数据结构变了（接口又改版了）。"
                "请在魔搭网页找到 LoRA 的 Model-Id 后用「手动添加」。"
            )

        items = []
        for m in models:
            if not isinstance(m, dict):
                continue
            items.append(
                {
                    "model_id": str(m.get("Path", "") + "/" + m.get("Name", "")).strip("/"),
                    "name": str(m.get("ChineseName") or m.get("Name") or ""),
                    "downloads": m.get("Downloads", 0),
                }
            )
        return _ok({"items": items, "source": url})
