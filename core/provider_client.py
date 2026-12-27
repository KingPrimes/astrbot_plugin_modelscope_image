"""自定义绘图接口的请求、任务轮询和图片解析。"""

from __future__ import annotations

import asyncio
import base64
import binascii
import json
import re
from contextlib import suppress
from io import BytesIO
from urllib.parse import urlsplit

import aiohttp
from PIL import Image

from .constants import MAX_IMAGE_BYTES, NEGATIVE_PROMPT_MAX_LEN, SIZE_RE
from .error_text import (
    DrawInputError,
    content_rejected,
    error_codes,
    error_detail,
    parse_error_body,
    read_error_body,
)
from .image_result import ReferenceImage, describe_download_failure, download_image, validate_image
from .ms_client import GenerateError
from .param_utils import parse_aspect
from .provider_models import list_provider_models
from .providers import (
    GEMINI_RATIOS,
    IMAGIFLY_MODELS_PATH,
    IMAGIFLY_REFERENCE_BYTES,
    MANUAL_MODEL,
    QUALITY_PROTOCOLS,
    ImageProvider,
    imagifly_steps,
    valid_quality,
    valid_size,
)

_MAX_JSON_BYTES = 2 * MAX_IMAGE_BYTES
_MARKDOWN_IMAGE = re.compile(r"!\[[^\]\n]*\]\((data:image/[a-zA-Z0-9.+-]+;base64,[A-Za-z0-9+/=]+|https?://[^\s)]+)\)")
_SERVICE_ERRORS = {
    "model_not_found", "model_not_supported", "model_not_available", "unsupported_model",
    "insufficient_quota", "rate_limit_exceeded", "upstream_error",
}
_IMAGIFLY_ERRORS = {
    "INVALID_REQUEST": "Imagifly 请求格式无效。",
    "INVALID_IMAGE_REQUEST": "请检查 Imagifly 模型、宽高比、分辨率、步数和参考图限制。",
    "UNAUTHORIZED": "请检查 Imagifly API Key 和账号状态。",
    "NOT_ENOUGH_CREDITS": "Imagifly 账号积分不足。",
    "CONCURRENCY_LIMIT": "Imagifly 并发任务已达上限，请稍后再试。",
    "GENERATION_NOT_FOUND": "Imagifly 未找到该任务，请检查平台任务记录。",
}


def _objects(value):
    return [item for item in value if isinstance(item, dict)] if isinstance(value, list) else []


def _object(value) -> dict:
    return value if isinstance(value, dict) else {}


def _error(
    payload: dict, status: int, protocol: str = "", *, raw_text: str = "", api_key: str = "",
) -> GenerateError:
    if content_rejected(payload, raw_text):
        return _blocked()
    detail = error_detail(payload, raw_text, secrets=(api_key,))
    error = payload.get("error")
    if protocol == "imagifly" and isinstance(error, str):
        hint = _IMAGIFLY_ERRORS.get(error)
        if hint:
            message = f"{hint}（{error}）"
            if detail and detail != error:
                message += f" {detail}"
            return GenerateError(
                message, http_status=status,
                retryable=status == 429, public_message=hint,
            )
    if status >= 400:
        text = f"绘图接口返回 HTTP {status}。"
        if detail:
            text = f"绘图接口返回 HTTP {status}：{detail}"
        return GenerateError(
            text, http_status=status,
            retryable=status >= 500 or status in {401, 403, 404, 405, 408, 429}
            or bool(error_codes(payload) & _SERVICE_ERRORS),
        )
    if detail:
        return GenerateError(f"绘图接口报告出图失败：{detail}", retryable=True)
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
    steps: int | str = "", negative_prompt: str = "",
) -> tuple[str, dict, dict | aiohttp.FormData]:
    base = provider.api_url
    model = provider.model
    protocol = provider.protocol
    version = base.rsplit("/", 1)[-1]
    if version not in {"v1", "v1beta"}:
        base += "/v1beta" if protocol == "gemini" else "/v1"
    headers = {"Authorization": f"Bearer {provider.api_key}"}
    if protocol == "imagifly":
        options = {
            "ratio": aspect, "resolutionTier": size, "quality": quality,
            "steps": steps, "negativePrompt": negative_prompt,
        }
        request_body: dict = {"model": model, "prompt": prompt, **{k: v for k, v in options.items() if v}}
        if reference_images:
            if any(len(raw) > IMAGIFLY_REFERENCE_BYTES for raw, _ in reference_images):
                raise DrawInputError("Imagifly 单张参考图不能超过 10 MiB。")
            request_body["referenceImages"] = [
                {"base64": base64.b64encode(raw).decode("ascii")} for raw, _ in reference_images
            ]
        return f"{base}/images/generations", headers, request_body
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


async def _read_json(response: aiohttp.ClientResponse, provider: ImageProvider) -> dict:
    if response.status >= 400:
        payload, raw_text = parse_error_body(await read_error_body(response))
        raise _error(payload, response.status, provider.protocol, raw_text=raw_text, api_key=provider.api_key)
    raw = bytearray()
    async for chunk in response.content.iter_chunked(64 * 1024):
        raw.extend(chunk)
        if len(raw) > _MAX_JSON_BYTES:
            break
    if response.status >= 300 or len(raw) > _MAX_JSON_BYTES:
        raise GenerateError(f"绘图接口返回了无效或过大的响应（HTTP {response.status}）。", retryable=True)
    try:
        payload = _object(json.loads(raw))
    except ValueError as exc:
        raise GenerateError(f"绘图接口没有返回有效的 JSON：{exc}", retryable=True) from exc
    failed = bool(payload.get("error")) or (provider.protocol == "imagifly" and payload.get("ok") is False)
    # 某些网关用 HTTP 200 和空错误码表示失败。成功时的说明文字也可能提到审核。
    if not any(payload.get(key) for key in ("data", "choices", "output", "candidates", "generation")):
        failed = failed or "error" in payload or bool(payload.get("errors") or payload.get("error_description"))
        if content_rejected(payload):
            raise _blocked()
    if failed:
        raise _error(payload, response.status, provider.protocol, api_key=provider.api_key)
    return payload


async def _check_imagifly_references(provider: ImageProvider, count: int) -> None:
    if provider.models_path == MANUAL_MODEL:
        return
    try:
        catalog = await list_provider_models(
            provider.api_url, provider.api_key, provider.protocol, IMAGIFLY_MODELS_PATH,
        )
    except (ValueError, aiohttp.ClientError, TimeoutError):
        # 目录不可用时仍允许手填模型，由服务端校验。
        return
    for item in catalog["items"]:
        limit = item.get("reference_limit")
        # 不支持参考图的模型由 Imagifly 自动切换，实际模型以 settings.model 为准。
        if item["id"] == provider.model and limit and count > limit:
            raise DrawInputError(f"当前 Imagifly 模型最多允许 {limit} 张参考图。")


async def _imagifly_result(
    session: aiohttp.ClientSession, url: str, headers: dict, payload: dict, provider: ImageProvider,
) -> str:
    generation = _object(payload.get("generation"))
    task_id = generation.get("id")
    if not isinstance(task_id, str) or not re.fullmatch(r"[a-zA-Z0-9_-]+", task_id):
        raise GenerateError("Imagifly 未返回有效任务 ID，请检查任务记录。")
    # 每次 POST 都会创建付费任务。轮询只读取已受理的任务。
    delay = 3
    while generation.get("status") == "generating":
        await asyncio.sleep(delay)
        try:
            async with session.get(f"{url}/{task_id}", headers=headers, allow_redirects=False) as response:
                result = await _read_json(response, provider)
        except (GenerateError, aiohttp.ClientError) as exc:
            if isinstance(exc, GenerateError) and not (
                exc.http_status == 429 or (exc.http_status or 0) >= 500
            ):
                raise
            delay = min(delay * 2, 15)
            continue
        delay = 3
        generation = _object(result.get("generation"))
        if generation.get("id", task_id) != task_id:
            raise GenerateError("Imagifly 返回的任务 ID 与提交结果不一致。")
    if generation.get("status") == "failed":
        if content_rejected(generation):
            raise _blocked()
        detail = error_detail(generation, secrets=(provider.api_key,))
        raise GenerateError(
            f"Imagifly 生成任务失败：{detail}" if detail else "Imagifly 生成任务失败，请查看平台任务记录。",
            retryable=True,
        )
    if generation.get("status") == "success":
        urls = generation.get("imageUrls")
        if isinstance(urls, list) and urls and (link := _image_link(urls[0])) and link[0] == "url":
            return link[1]
    raise GenerateError("Imagifly 未返回有效的任务状态或图片链接。")


async def generate_with_provider(
    provider: ImageProvider, prompt: str, size: str, aspect: str, timeout_seconds: int,
    *, quality: str = "", reference_images: tuple[ReferenceImage, ...] = (), operation: str = "generate",
    steps: int | str = "", negative_prompt: str = "",
) -> tuple[tuple[bytes, str], dict]:
    protocol = provider.protocol
    size = size.strip().lower().replace("×", "x")
    ratio = ""
    if protocol == "imagifly":
        ratio = "Auto" if aspect.lower() == "auto" else _requested_ratio(aspect or size) or provider.aspect
        if size and not valid_size(protocol, size) and not _requested_ratio(size):
            raise DrawInputError("Imagifly 分辨率档位必须是 1k 或 2k。")
        size = size if valid_size(protocol, size) else provider.size.lower()
        quality = quality or provider.quality
        if quality and not valid_quality(protocol, quality):
            raise DrawInputError("Imagifly 画质必须是 standard 或 high。")
        steps = imagifly_steps(steps or provider.steps)
        negative_prompt = negative_prompt.strip() or provider.negative_prompt
        if len(negative_prompt) > NEGATIVE_PROMPT_MAX_LEN:
            raise DrawInputError(f"负向提示词不能超过 {NEGATIVE_PROMPT_MAX_LEN} 字。")
    elif protocol == "gemini":
        ratio = _requested_ratio(aspect or size) or provider.aspect or _requested_ratio(provider.size)
        configured_size = provider.size if valid_size(protocol, provider.size) else ""
        size = size.upper() if valid_size(protocol, size.upper()) else configured_size
    elif protocol in QUALITY_PROTOCOLS:
        size, ratio = _openai_size(provider, size, aspect)
        quality = quality or provider.quality
    else:
        size = ""
    if protocol not in QUALITY_PROTOCOLS and protocol != "imagifly":
        quality = ""
    url, headers, body = _request(
        provider, prompt, size, ratio, quality, reference_images=reference_images, operation=operation,
        steps=steps, negative_prompt=negative_prompt,
    )
    payload_args = {"data": body} if isinstance(body, aiohttp.FormData) else {"json": body}
    timeout = aiohttp.ClientTimeout(total=timeout_seconds, sock_connect=30)
    async with asyncio.timeout(timeout_seconds), aiohttp.ClientSession(timeout=timeout) as session:
        if protocol == "imagifly" and reference_images:
            await _check_imagifly_references(provider, len(reference_images))
        async with session.post(url, headers=headers, allow_redirects=False, **payload_args) as response:
            payload = await _read_json(response, provider)
        if protocol == "imagifly":
            kind, value = "url", await _imagifly_result(session, url, headers, payload, provider)
        else:
            kind, value = _response_image(protocol, payload)
    try:
        if kind == "url":
            image = await download_image(value)
        else:
            if len(value) > ((MAX_IMAGE_BYTES + 2) // 3) * 4:
                raise DrawInputError("图片超过大小上限")
            image = validate_image(base64.b64decode(value, validate=True))
        with Image.open(BytesIO(image[0]), formats=("PNG", "JPEG", "WEBP")) as opened:
            actual_size = f"{opened.width}x{opened.height}"
            opened.verify()
    except (ValueError, binascii.Error, OSError, aiohttp.ClientError, Image.DecompressionBombError) as exc:
        detail = describe_download_failure(exc)
        raise GenerateError(f"绘图接口返回的图片无效或无法下载：{detail}", retryable=True) from exc
    used: dict = {"model": provider.model, "size": actual_size}
    if protocol == "imagifly":
        settings = _object(payload.get("settings"))
        if isinstance(settings.get("model"), str) and settings["model"]:
            used["model"] = settings["model"]
        if settings.get("steps", steps):
            used["steps"] = settings.get("steps", steps)
        if negative_prompt:
            used["negative_prompt"] = negative_prompt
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
