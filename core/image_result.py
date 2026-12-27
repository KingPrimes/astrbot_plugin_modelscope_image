"""下载生成图片，构建可供 LLM 查看画面的标准工具内容块。"""

from __future__ import annotations

import base64
import binascii
from io import BytesIO

import aiohttp
from mcp.types import ImageContent
from PIL import Image

from .constants import MAX_IMAGE_BYTES
from .error_text import DrawInputError

type ReferenceImage = tuple[bytes, str]
_REFERENCE_FORMATS = ("PNG", "JPEG", "WEBP")


def describe_download_failure(error: Exception) -> str:
    """下载异常可能带有完整的临时图片地址，仅保留状态和可操作的原因。"""
    if isinstance(error, aiohttp.ClientResponseError) and error.status:
        return f"图片服务器返回 HTTP {error.status}。"
    if isinstance(error, TimeoutError):
        return "下载图片超时。"
    if isinstance(error, aiohttp.ClientError):
        return "无法连接图片服务器。"
    if isinstance(error, DrawInputError):
        return str(error)
    return "图片编码或格式无效。"


def sniff_image_mime(raw: bytes | bytearray, fallback: str = "image/png") -> str:
    if raw[:3] == b"\xff\xd8\xff":
        return "image/jpeg"
    if raw[:8] == b"\x89PNG\r\n\x1a\n":
        return "image/png"
    if raw[:4] == b"RIFF" and raw[8:12] == b"WEBP":
        return "image/webp"
    return fallback


async def download_image(url: str) -> tuple[bytes, str]:
    """读取有大小及时间限制的图片。"""
    timeout = aiohttp.ClientTimeout(total=60, sock_connect=15)
    async with (
        aiohttp.ClientSession(timeout=timeout) as session,
        session.get(url) as response,
    ):
        response.raise_for_status()
        if response.content_length is not None and response.content_length > MAX_IMAGE_BYTES:
            raise DrawInputError("图片超过大小上限")
        raw = bytearray()
        async for chunk in response.content.iter_chunked(64 * 1024):
            raw.extend(chunk)
            if len(raw) > MAX_IMAGE_BYTES:
                raise DrawInputError("图片超过大小上限")
    return validate_image(bytes(raw))


def validate_image(raw: bytes) -> tuple[bytes, str]:
    if len(raw) > MAX_IMAGE_BYTES:
        raise DrawInputError("图片超过大小上限")
    mime = sniff_image_mime(raw, fallback="")
    if not mime:
        raise DrawInputError("图片为空或不是支持的 PNG、JPEG、WebP 格式")
    return raw, mime


def validate_reference_image(data: bytes | str) -> ReferenceImage:
    if isinstance(data, str):
        if len(data) > ((MAX_IMAGE_BYTES + 2) // 3) * 4:
            raise DrawInputError("参考图超过 20 MiB。")
        try:
            data = base64.b64decode(data, validate=True)
        except (ValueError, binascii.Error) as exc:
            raise DrawInputError("参考图编码无效。") from exc
    raw, mime = validate_image(data)
    try:
        with Image.open(BytesIO(raw), formats=_REFERENCE_FORMATS) as image:
            if image.width * image.height > 16_777_216 or getattr(image, "is_animated", False):
                raise DrawInputError("请使用不超过 1678 万像素的静态参考图。")
            image.verify()
    except (OSError, SyntaxError, Image.DecompressionBombError) as exc:
        raise DrawInputError("参考图无法读取，请使用有效的 PNG、JPEG 或 WebP。") from exc
    return raw, mime


async def download_image_content(url: str) -> ImageContent:
    return make_image_content(*await download_image(url))


def make_image_content(raw: bytes, mime: str) -> ImageContent:
    return ImageContent(type="image", data=base64.b64encode(raw).decode("ascii"), mimeType=mime)
