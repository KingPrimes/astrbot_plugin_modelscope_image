"""Text-to-image requests for the four configurable protocols."""

from __future__ import annotations

import base64
import binascii
import json
import re
from contextlib import suppress
from io import BytesIO
from urllib.parse import urlsplit

import aiohttp
from PIL import Image

from .constants import MAX_IMAGE_BYTES, SIZE_RE
from .image_result import ReferenceImage, download_image, validate_image
from .ms_client import GenerateError
from .param_utils import parse_aspect
from .providers import GEMINI_RATIOS, QUALITY_PROTOCOLS, ImageProvider, valid_size

_MAX_JSON_BYTES = 2 * MAX_IMAGE_BYTES
_MARKDOWN_IMAGE = re.compile(r"!\[[^\]\n]*\]\((data:image/[a-zA-Z0-9.+-]+;base64,[A-Za-z0-9+/=]+|https?://[^\s)]+)\)")
_POLICY_ERRORS = {
    "content_filter", "content_policy_violation", "image_content_policy_violation",
    "moderation_blocked", "safety_violations", "responsible_ai_policy_violation",
}
_SERVICE_ERRORS = {
    "model_not_found", "model_not_supported", "model_not_available", "unsupported_model",
    "insufficient_quota", "rate_limit_exceeded", "upstream_error",
}


def _objects(value):
    return [item for item in value if isinstance(item, dict)] if isinstance(value, list) else []


def _object(value) -> dict:
    return value if isinstance(value, dict) else {}


def _error(payload: dict, status: int) -> GenerateError:
    info = _object(payload.get("error"))
    codes = {str(info.get(key) or "").casefold() for key in ("code", "type", "status")}
    message = str(info.get("message") or "").casefold()
    rejected = bool(codes & _POLICY_ERRORS) or any(
        phrase in message for phrase in ("content policy", "safety policy", "content filter")
    )
    if rejected:
        return GenerateError("绘图接口拒绝了这条提示词。", content_rejected=True)
    if status >= 400:
        return GenerateError(
            f"绘图接口返回 HTTP {status}。", http_status=status,
            retryable=status >= 500 or status in {401, 403, 404, 405, 408, 429}
            or bool(codes & _SERVICE_ERRORS),
        )
    return GenerateError("绘图接口报告出图失败。", retryable=True)


def _blocked() -> GenerateError:
    return GenerateError("绘图接口拒绝了这条提示词。", content_rejected=True)


def _image_link(value) -> tuple[str, str] | None:
    if isinstance(value, str):
        if value.startswith("data:image/"):
            header, sep, encoded = value.partition(",")
            if sep and header.endswith(";base64"):
                return ("base64", encoded)
        else:
            with suppress(ValueError):
                url = urlsplit(value)
                if url.scheme in {"http", "https"} and url.hostname and url.username is None:
                    return ("url", value)
    return None


def _chat_image(payload: dict) -> tuple[str, str] | None:
    for choice in _objects(payload.get("choices")):
        message = _object(choice.get("message"))
        content = message.get("content")
        parts = _objects(content)
        if (message.get("refusal") or choice.get("finish_reason") == "content_filter"
                or any(part.get("type") == "refusal" for part in parts)):
            raise _blocked()
        for part in _objects(message.get("images")) + parts:
            image_url = part.get("image_url")
            if link := _image_link(_object(image_url).get("url") if isinstance(image_url, dict) else image_url):
                return link
        if isinstance(content, str) and (matched := _MARKDOWN_IMAGE.search(content)):
            return _image_link(matched[1])
    return None


def _response_image(protocol: str, payload: dict) -> tuple[str, str]:
    if protocol == "images":
        for item in _objects(payload.get("data")):
            if isinstance(item.get("b64_json"), str) and item["b64_json"]:
                return ("base64", item["b64_json"])
            if link := _image_link(item.get("url")):
                return link
    elif protocol == "chat_completions":
        if link := _chat_image(payload):
            return link
    elif protocol == "responses":
        if _object(payload.get("incomplete_details")).get("reason") == "content_filter":
            raise _blocked()
        for item in _objects(payload.get("output")):
            if any(part.get("type") == "refusal" for part in _objects(item.get("content"))):
                raise _blocked()
            if (item.get("type") == "image_generation_call"
                    and isinstance(item.get("result"), str) and item["result"]):
                return ("base64", item["result"])
    else:
        if _object(payload.get("promptFeedback")).get("blockReason"):
            raise _blocked()
        for candidate in _objects(payload.get("candidates")):
            if candidate.get("finishReason") in {"SAFETY", "IMAGE_SAFETY", "PROHIBITED_CONTENT",
                                                 "IMAGE_PROHIBITED_CONTENT", "BLOCKLIST"}:
                raise _blocked()
            for part in _objects(_object(candidate.get("content")).get("parts")):
                if part.get("thought"):
                    continue
                inline = _object(part.get("inlineData") or part.get("inline_data"))
                mime = inline.get("mimeType") or inline.get("mime_type")
                if (isinstance(mime, str) and mime.startswith("image/")
                        and isinstance(inline.get("data"), str) and inline["data"]):
                    return ("base64", inline["data"])
    raise GenerateError("接口没有返回可用图片，请检查模型是否支持此协议的文生图。", retryable=True)


_ASPECT_VALUES = {ratio: int(ratio.split(":")[0]) / int(ratio.split(":")[1]) for ratio in GEMINI_RATIOS}


def _requested_ratio(aspect: str) -> str:
    aspect = aspect.strip().replace("：", ":")
    if aspect in _ASPECT_VALUES:
        return aspect
    if match := SIZE_RE.fullmatch(parse_aspect(aspect)):
        width, height = map(int, match.groups())
        if height:
            return min(_ASPECT_VALUES, key=lambda ratio: abs(width / height - _ASPECT_VALUES[ratio]))
    return ""


def _openai_size(provider: ImageProvider, size: str, aspect: str) -> tuple[str, str]:
    if valid_size(provider.protocol, size):
        return size, ""
    ratio = _requested_ratio(aspect) or (provider.aspect if not provider.size else "")
    if not ratio:
        return provider.size, ""
    value = _ASPECT_VALUES[ratio]
    if value == 1:
        return "1024x1024", ratio
    model = provider.image_model or provider.model
    if model.rsplit("/", 1)[-1].startswith(("gpt-image-2", "chatgpt-image-latest")):
        width, height = (1536, round(96 / value) * 16) if value > 1 else (round(96 * value) * 16, 1536)
        return f"{width}x{height}", ratio
    return ("1024x1536" if value < 1 else "1536x1024"), ratio


def _request(
    provider: ImageProvider, prompt: str, size: str, aspect: str = "", quality: str = "",
    *, reference_images: tuple[ReferenceImage, ...] = (), operation: str = "generate",
) -> tuple[str, dict, dict | aiohttp.FormData]:
    base = provider.api_url
    model = provider.model
    protocol = provider.protocol
    version = base.rsplit("/", 1)[-1]
    if version not in {"v1", "v1beta"}:
        base += "/v1beta" if protocol == "gemini" else "/v1"
    headers = {"Authorization": f"Bearer {provider.api_key}"}
    encoded = [
        (mime, base64.b64encode(raw).decode("ascii"))
        for raw, mime in reference_images
    ] if protocol != "images" else []
    if protocol == "gemini":
        config: dict = {"responseModalities": ["TEXT", "IMAGE"]}
        image_config = {}
        if aspect:
            image_config["aspectRatio"] = aspect
        if size:
            image_config["imageSize"] = size
        if image_config:
            config["imageConfig"] = image_config
        url = f"{base}/models/{model}:generateContent"
        parts = [{"text": prompt}] + [
            {"inlineData": {"mimeType": mime, "data": data}}
            for mime, data in encoded
        ]
        return url, {"x-goog-api-key": provider.api_key}, {
            "contents": [{"parts": parts}], "generationConfig": config,
        }
    if protocol == "images":
        body = {"model": model, "prompt": prompt, "n": 1}
        if size:
            body["size"] = size
        if quality:
            body["quality"] = quality
        if reference_images:
            form = aiohttp.FormData()
            for key, value in body.items():
                form.add_field(key, str(value))
            field = "image" if len(reference_images) == 1 else "image[]"
            extensions = {"image/png": "png", "image/jpeg": "jpg", "image/webp": "webp"}
            for index, (raw, mime) in enumerate(reference_images, start=1):
                form.add_field(field, raw, filename=f"reference-{index}.{extensions[mime]}", content_type=mime)
            return f"{base}/images/edits", headers, form
        return f"{base}/images/generations", headers, body
    if protocol == "responses":
        tool = {"type": "image_generation"}
        if provider.image_model:
            tool["model"] = provider.image_model
        if size:
            tool["size"] = size
        if quality:
            tool["quality"] = quality
        input_: str | list[dict] = prompt
        if encoded:
            content = [{"type": "input_text", "text": prompt}] + [
                {"type": "input_image", "image_url": f"data:{mime};base64,{data}", "detail": "auto"}
                for mime, data in encoded
            ]
            input_ = [{"role": "user", "content": content}]
            if operation == "edit":
                tool["action"] = "edit"
        return f"{base}/responses", headers, {
            "model": model, "input": input_, "tools": [tool],
            "tool_choice": {"type": "image_generation"},
        }
    message: str | list[dict] = prompt
    if encoded:
        message = [{"type": "text", "text": prompt}] + [
            {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{data}"}}
            for mime, data in encoded
        ]
    return f"{base}/chat/completions", headers, {
        "model": model, "messages": [{"role": "user", "content": message}],
        "modalities": ["text", "image"], "stream": False,
    }


async def generate_with_provider(
    provider: ImageProvider, prompt: str, size: str, aspect: str, timeout_seconds: int,
    *, quality: str = "", reference_images: tuple[ReferenceImage, ...] = (), operation: str = "generate",
) -> tuple[tuple[bytes, str], dict]:
    protocol = provider.protocol
    size = size.strip().lower().replace("×", "x")
    ratio = ""
    if protocol == "gemini":
        ratio = _requested_ratio(aspect or size) or provider.aspect or _requested_ratio(provider.size)
        configured_size = provider.size if valid_size(protocol, provider.size) else ""
        size = size.upper() if valid_size(protocol, size.upper()) else configured_size
    elif protocol in QUALITY_PROTOCOLS:
        size, ratio = _openai_size(provider, size, aspect)
    else:
        size = ""
    quality = (quality or provider.quality) if protocol in QUALITY_PROTOCOLS else ""
    url, headers, body = _request(
        provider, prompt, size, ratio, quality, reference_images=reference_images, operation=operation,
    )
    payload_args = {"data": body} if isinstance(body, aiohttp.FormData) else {"json": body}
    timeout = aiohttp.ClientTimeout(total=timeout_seconds, sock_connect=30)
    async with (
        aiohttp.ClientSession(timeout=timeout) as session,
        session.post(url, headers=headers, allow_redirects=False, **payload_args) as response,
    ):
        raw = bytearray()
        limit = _MAX_JSON_BYTES if response.status < 400 else 64 * 1024
        async for chunk in response.content.iter_chunked(64 * 1024):
            raw.extend(chunk)
            if len(raw) > limit:
                break
        if response.status >= 400:
            payload = {}
            with suppress(ValueError):
                payload = _object(json.loads(raw))
            raise _error(payload, response.status)
        if response.status >= 300 or len(raw) > limit:
            raise GenerateError("绘图接口返回了无效或过大的响应。", retryable=True)
        try:
            payload = _object(json.loads(raw))
        except ValueError as exc:
            raise GenerateError("绘图接口没有返回有效的 JSON。", retryable=True) from exc

    if payload.get("error"):
        raise _error(payload, 200)
    kind, value = _response_image(provider.protocol, payload)
    try:
        if kind == "url":
            image = await download_image(value)
        else:
            if len(value) > ((MAX_IMAGE_BYTES + 2) // 3) * 4:
                raise ValueError("图片超过大小上限")
            image = validate_image(base64.b64decode(value, validate=True))
        with Image.open(BytesIO(image[0]), formats=("PNG", "JPEG", "WEBP")) as opened:
            actual_size = f"{opened.width}x{opened.height}"
            opened.verify()
    except (ValueError, binascii.Error, OSError, aiohttp.ClientError, Image.DecompressionBombError) as exc:
        raise GenerateError("绘图接口返回的图片无效或无法下载。", retryable=True) from exc
    used = {"model": provider.model, "size": actual_size}
    if size:
        used["requested_size"] = size
    if ratio:
        used["requested_aspect"] = ratio
    if quality:
        used["quality"] = quality
    if provider.image_model:
        used["image_model"] = provider.image_model
    if reference_images:
        used["operation"] = operation
        used["reference_count"] = len(reference_images)
    return image, used
