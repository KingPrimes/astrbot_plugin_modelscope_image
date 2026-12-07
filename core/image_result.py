"""下载生成图片，构建可供 LLM 查看画面的标准工具内容块。"""

from __future__ import annotations

import base64

import aiohttp
from mcp.types import ImageContent

from .constants import MAX_IMAGE_BYTES


def sniff_image_mime(raw: bytes | bytearray, fallback: str = "image/png") -> str:
    if raw[:3] == b"\xff\xd8\xff":
        return "image/jpeg"
    if raw[:8] == b"\x89PNG\r\n\x1a\n":
        return "image/png"
    if raw[:4] == b"RIFF" and raw[8:12] == b"WEBP":
        return "image/webp"
    return fallback


async def download_image(url: str) -> tuple[bytes, str]:
    """读取有大小及时间限制的图片，不携带魔搭 API 密钥。"""
    timeout = aiohttp.ClientTimeout(total=60, sock_connect=15)
    async with (
        aiohttp.ClientSession(timeout=timeout) as session,
        session.get(url) as response,
    ):
        response.raise_for_status()
        if response.content_length is not None and response.content_length > MAX_IMAGE_BYTES:
            raise ValueError("图片超过大小上限")
        raw = bytearray()
        async for chunk in response.content.iter_chunked(64 * 1024):
            raw.extend(chunk)
            if len(raw) > MAX_IMAGE_BYTES:
                raise ValueError("图片超过大小上限")
    mime = sniff_image_mime(raw, fallback="")
    if not mime:
        raise ValueError("图片为空或不是支持的 PNG、JPEG、WebP 格式")
    return bytes(raw), mime


async def download_image_content(url: str) -> ImageContent:
    raw, mime = await download_image(url)
    return ImageContent(type="image", data=base64.b64encode(raw).decode("ascii"), mimeType=mime)
