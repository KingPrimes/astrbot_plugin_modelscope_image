"""Interface profiles and request routing configuration."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from urllib.parse import urlsplit

from .constants import NEGATIVE_PROMPT_MAX_LEN
from .error_text import DrawInputError

LEGACY_PROVIDER = "modelscope"
PROTOCOLS = {
    "images": "OpenAI Images",
    "chat_completions": "Chat Completions",
    "responses": "OpenAI Responses",
    "gemini": "Gemini",
    "imagifly": "梦飞 Imagifly",
}
DEFAULT_MODELSCOPE_URL = "https://api-inference.modelscope.cn/"
IMAGIFLY_URL = "https://imagifly.net/api/v1"
IMAGIFLY_MODELS_PATH = "/v1/images/models"
IMAGIFLY_QUALITIES = ("standard", "high")
IMAGIFLY_TIERS = ("1k", "2k")
IMAGIFLY_STEPS = ("low", "standard", "high")
IMAGIFLY_REFERENCE_BYTES = 10 * 1024 * 1024
MAX_PROFILES = 8
MODEL_LIST_PATHS = ("/v1/models", "/v1beta/models")
MANUAL_MODEL = "manual"
_PROFILE_ID = re.compile(r"[a-zA-Z0-9_-]{1,64}")
_PIXEL_SIZE = re.compile(r"[1-9][0-9]{0,4}x[1-9][0-9]{0,4}")
GEMINI_RATIOS = ("1:1", "2:3", "3:2", "3:4", "4:3", "4:5", "5:4", "9:16", "16:9", "21:9")
GEMINI_SIZES = ("1K", "2K", "4K")
IMAGE_QUALITIES = ("auto", "low", "medium", "high")
QUALITY_PROTOCOLS = {"images", "responses"}


@dataclass(frozen=True, slots=True)
class ImageProvider:
    id: str
    name: str
    protocol: str
    api_url: str
    model: str
    api_key: str = field(repr=False)
    size: str = ""
    image_model: str = ""
    models_path: str = ""
    aspect: str = ""
    quality: str = ""
    timeout_seconds: int | None = None
    steps: int | str = ""
    negative_prompt: str = ""


def imagifly_steps(value: object) -> int | str:
    if isinstance(value, str):
        value = value.strip().lower()
        if not value or value in IMAGIFLY_STEPS:
            return value
        if re.fullmatch(r"[0-9]{1,32}", value):
            value = int(value)
    if type(value) is int and value > 0:
        return value
    raise DrawInputError("Imagifly 步数请填写正整数、low、standard 或 high。")


def read_timeout_seconds(value: object) -> int | None:
    if isinstance(value, str):
        value = value.strip()
        if not value:
            return None
        if re.fullmatch(r"[0-9]{1,4}", value):
            value = int(value)
    if value is None:
        return None
    if type(value) is not int or not 30 <= value <= 3600:
        raise DrawInputError("出图超时必须是 30 到 3600 秒之间的整数。")
    return value


def default_models_path(protocol: str) -> str:
    if protocol == "imagifly":
        return IMAGIFLY_MODELS_PATH
    return "/v1beta/models" if protocol == "gemini" else "/v1/models"


def valid_models_path(protocol: str, path: str) -> bool:
    return path == IMAGIFLY_MODELS_PATH if protocol == "imagifly" else path in MODEL_LIST_PATHS


def valid_quality(protocol: str, quality: str) -> bool:
    if protocol == "imagifly":
        return quality in IMAGIFLY_QUALITIES
    return protocol in QUALITY_PROTOCOLS and quality in IMAGE_QUALITIES


def valid_aspect(protocol: str, aspect: str) -> bool:
    if protocol == "imagifly":
        return aspect == "Auto" or aspect in GEMINI_RATIOS
    return protocol != "chat_completions" and aspect in GEMINI_RATIOS


def http_base_url(value: str) -> str:
    try:
        parts = urlsplit(value)
        valid = (
            parts.scheme in {"http", "https"} and parts.hostname
            and parts.username is None and parts.password is None
            and parts.query == "" and parts.fragment == ""
            and not any(char.isspace() or ord(char) < 32 for char in value)
            and "\\" not in value and (parts.port is None or parts.port > 0)
        )
    except ValueError:
        valid = False
    if not valid:
        raise ValueError("接口地址必须是 HTTP(S) 基础地址，且不能包含账号、查询参数或片段。")
    return value.rstrip("/")


def modelscope_position(value, profiles: tuple[ImageProvider, ...]) -> int:
    if value is None:
        return len(profiles)
    if type(value) is not int or not 0 <= value <= MAX_PROFILES:
        raise ValueError("魔搭接口的备用排序位置无效。")
    return min(value, len(profiles))


def provider_api_key(
    value: str, identifier: str, api_url: str, protocol: str, previous: tuple[ImageProvider, ...],
) -> str:
    if not value and (saved := next((item for item in previous if item.id == identifier), None)):
        if saved.api_url != api_url or saved.protocol != protocol:
            raise ValueError("接口已更改地址或协议，请重新填写 API Key。")
        value = saved.api_key
    if not value or any(char.isspace() or ord(char) < 32 for char in value):
        raise ValueError("请填写有效的 API Key。")
    return value


def valid_size(protocol: str, size: str) -> bool:
    if protocol == "imagifly":
        return size.lower() in IMAGIFLY_TIERS
    if protocol == "gemini":
        return size in GEMINI_SIZES
    return protocol in {"images", "responses"} and (
        size == "auto" or bool(_PIXEL_SIZE.fullmatch(size))
    )


def read_providers(
    raw: str | list | None, default: str, previous: tuple[ImageProvider, ...] = (),
) -> tuple[ImageProvider, ...]:
    if isinstance(raw, str):
        try:
            raw = json.loads(raw) if raw.strip() else []
        except ValueError as exc:
            raise ValueError("接口配置必须是合法的 JSON 数组。") from exc
    if raw is None:
        raw = []
    if not isinstance(raw, list) or len(raw) > MAX_PROFILES:
        raise ValueError(f"接口配置必须是数组，最多保存 {MAX_PROFILES} 套。")

    providers = []
    seen = {LEGACY_PROVIDER}
    for index, item in enumerate(raw, start=1):
        if not isinstance(item, dict):
            raise ValueError(f"第 {index} 套接口格式无效。")
        limits = {"id": 64, "name": 60, "protocol": 32, "api_url": 512, "model": 200,
                  "api_key": 1024, "size": 32, "image_model": 200, "models_path": 32,
                  "aspect": 32, "quality": 16}
        values = {}
        for key, limit in limits.items():
            value = item.get(key, "")
            if not isinstance(value, str) or len(value) > limit:
                raise ValueError(f"第 {index} 套接口的 {key} 格式或长度无效。")
            values[key] = value.strip()

        identifier, protocol = values["id"], values["protocol"]
        if not _PROFILE_ID.fullmatch(identifier) or identifier in seen:
            raise ValueError(f"第 {index} 套接口的 ID 无效或重复。")
        if protocol not in PROTOCOLS or not values["name"] or not values["model"]:
            raise ValueError(f"第 {index} 套接口需要名称、协议和模型 ID。")
        if protocol == "imagifly":
            values["api_url"] = values["api_url"] or IMAGIFLY_URL
            values["size"] = values["size"].lower()
            if values["aspect"].lower() == "auto":
                values["aspect"] = "Auto"
        values["api_url"] = http_base_url(values["api_url"])
        values["models_path"] = values["models_path"] or default_models_path(protocol)
        if values["models_path"] != MANUAL_MODEL and not valid_models_path(protocol, values["models_path"]):
            raise ValueError(f"第 {index} 套接口的模型列表路径无效。")
        if protocol == "gemini":
            values["model"] = values["model"].removeprefix("models/")
            if not re.fullmatch(r"[A-Za-z0-9_.-]+", values["model"]):
                raise ValueError(f"第 {index} 套接口的 Gemini 模型 ID 无效。")
            if values["size"] in GEMINI_RATIOS:  # 旧配置将宽高比保存在 size
                values["aspect"] = values["aspect"] or values["size"]
                values["size"] = ""
            values["size"] = values["size"].upper()
        if values["aspect"] and not valid_aspect(protocol, values["aspect"]):
            raise ValueError(f"第 {index} 套接口的默认宽高比无效。")
        if values["quality"] and not valid_quality(protocol, values["quality"]):
            raise ValueError(f"第 {index} 套接口的默认画质无效。")
        if values["size"] and not valid_size(protocol, values["size"]):
            raise ValueError(f"第 {index} 套接口的默认尺寸或比例无效。")
        if protocol != "responses":
            values["image_model"] = ""
        try:
            steps: int | str = ""
            negative_prompt = ""
            if protocol == "imagifly":
                steps = imagifly_steps(item.get("steps", ""))
                negative_prompt = item.get("negative_prompt", "")
                if not isinstance(negative_prompt, str) or len(negative_prompt) > NEGATIVE_PROMPT_MAX_LEN:
                    raise ValueError(f"负向提示词必须是 {NEGATIVE_PROMPT_MAX_LEN} 字以内的文本。")
            timeout_seconds = read_timeout_seconds(item.get("timeout_seconds"))
            values["api_key"] = provider_api_key(
                values["api_key"], identifier, values["api_url"], protocol, previous,
            )
        except ValueError as exc:
            raise ValueError(f"第 {index} 套接口：{exc}") from exc
        seen.add(identifier)
        providers.append(ImageProvider(**values, timeout_seconds=timeout_seconds,
                                       steps=steps, negative_prompt=negative_prompt.strip()))

    if not isinstance(default, str) or default not in seen:
        raise ValueError("默认接口必须是已保存的一套接口。")
    return tuple(providers)
