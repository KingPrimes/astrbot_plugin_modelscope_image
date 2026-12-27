"""接口错误的提取、分类与脱敏。"""

from __future__ import annotations

import json
import re
from collections.abc import Iterable, Iterator

import aiohttp

DEFAULT_ERROR_LIMIT = 300
_MAX_ERROR_BYTES = 64 * 1024
_HTML_TAG = re.compile(r"<[^>]{1,200}>")
_DETAIL_FIELDS = ("message", "detail", "msg", "error_description")
_POLICY_ERRORS = {
    "content_filter", "content_policy_violation", "image_content_policy_violation",
    "moderation_blocked", "safety_violations", "responsible_ai_policy_violation",
}
_POLICY_PHRASES = (
    "content policy", "safety policy", "content filter",
    "input data may contain inappropriate content",
)

_URL = re.compile(r"""(?i)https?://[^\s"'<>]+""")
_URL_USERINFO = re.compile(r"(?i)\b([a-z][a-z0-9+.-]*://)[^/\s@]+@")
_AUTH = re.compile(r"(?i)\b(bearer|basic)\s+[a-z0-9._~+/=-]+")
_CREDENTIAL = re.compile(
    r"""(?i)(\b(?:api[_-]?key|key|token|access[_-]?token|refresh[_-]?token|secret|"""
    r"""client[_-]?secret|signature|sig|password|passwd|pwd|auth|authorization|credential|"""
    r"""x-api-key|x-goog-api-key|x-(?:amz|goog|oss)-(?:signature|credential|security-token)|"""
    r"""ossaccesskeyid|awsaccesskeyid|googleaccessid)\b["']?\s*[:=]\s*)"""
    r"""(?:"(?:\\.|[^"\\])*"|'(?:\\.|[^'\\])*'|(?:bearer\s+|basic\s+)?[^\s,;&#"'{}\]]+)"""
)
_KEY_LIKE = re.compile(
    r"(?i)\b(?:sk|ms|ak|pk|rk|api[_-]?key|token|secret)[-_][a-z0-9_-]{10,}\b"
    r"|\bAIza[0-9A-Za-z_-]{20,}\b"
)
_DATA_IMAGE = re.compile(r"(?i)(data:image/[a-z0-9.+-]+;base64,)[a-z0-9+/=]+")
_SPACE = re.compile(r"\s+")


class DrawInputError(ValueError):
    """插件主动给出的参数校验提示，可以直接展示给用户。"""


async def read_error_body(response: aiohttp.ClientResponse) -> str:
    """只展示完整的错误响应，避免读到半截凭据导致无法脱敏。"""
    raw = bytearray()
    async for chunk in response.content.iter_chunked(8192):
        if len(raw) + len(chunk) > _MAX_ERROR_BYTES:
            return ""
        raw.extend(chunk)
    return raw.decode("utf-8", errors="replace")


def parse_error_body(body: str) -> tuple[dict, str]:
    """JSON 只提取已知错误字段，纯文本和网关错误页提供文本回退。"""
    try:
        parsed = json.loads(body)
    except ValueError:
        return {}, " ".join(_HTML_TAG.sub(" ", body).split())
    if isinstance(parsed, str):
        return {}, parsed.strip()
    return (parsed if isinstance(parsed, dict) else {}), ""


def _error_fields(payload: dict, keys: tuple[str, ...]) -> Iterator[str]:
    for source in (payload.get("error"), payload.get("errors"), payload):
        for item in source if isinstance(source, list) else (source,):
            if isinstance(item, str) and isinstance(source, list) and "message" in keys and item.strip():
                yield item.strip()
            if not isinstance(item, dict):
                continue
            for key in keys:
                value = item.get(key)
                if isinstance(value, str) and value.strip():
                    yield value.strip()


def error_detail(
    payload: dict, raw_text: str = "", *, secrets: Iterable[str] = (), limit: int = 500,
) -> str:
    """具体原因优先于字符串错误码，先按本次请求的凭据脱敏再截断。"""
    detail = (
        next(_error_fields(payload, _DETAIL_FIELDS), "")
        or next(_error_fields(payload, ("error", "errors", "code", "type")), "")
        or raw_text
    )
    return sanitize_error_text(detail, secrets, limit=limit, hide_urls=True)


def error_codes(payload: dict) -> set[str]:
    fields = ("code", "type", "status", "error", "errors")
    return {value.casefold() for value in _error_fields(payload, fields)}


def content_rejected(payload: dict, raw_text: str = "") -> bool:
    if error_codes(payload) & _POLICY_ERRORS:
        return True
    # 展示详情时只选一项，但审核拒绝可能出现在任一错误字段中。
    fields = (*_DETAIL_FIELDS, "error", "errors")
    for value in (*_error_fields(payload, fields), raw_text):
        text = value.casefold()
        if text in _POLICY_ERRORS or any(phrase in text for phrase in _POLICY_PHRASES):
            return True
    return False


def _clean_secrets(secrets: Iterable[str] | None) -> tuple[str, ...]:
    if not secrets:
        return ()
    values = {
        item.strip()
        for item in secrets
        if isinstance(item, str) and item.strip()
    }
    return tuple(sorted(values, key=len, reverse=True))


def sanitize_error_text(
    message: object,
    secrets: Iterable[str] | None = None,
    *,
    limit: int = DEFAULT_ERROR_LIMIT,
    hide_urls: bool = False,
) -> str:
    """把异常或错误文本脱敏并压缩成单行；超长时截断。"""
    text = str(message or "")
    if hide_urls:
        text = _URL.sub("***", text)
    text = _DATA_IMAGE.sub(r"\1***", text)
    text = _URL_USERINFO.sub(r"\1***@", text)
    text = _CREDENTIAL.sub(r"\1***", text)
    text = _AUTH.sub(r"\1 ***", text)
    for secret in _clean_secrets(secrets):
        text = text.replace(secret, "***")
    text = _KEY_LIKE.sub("***", text)
    text = _SPACE.sub(" ", text).strip()
    if limit > 0 and len(text) > limit:
        text = text[:limit - 1].rstrip() + "…"
    return text
