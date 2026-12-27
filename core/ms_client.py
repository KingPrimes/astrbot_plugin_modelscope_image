"""魔搭 ModelScope 图片推理 API 客户端：单次提交 + 轮询，不含重试策略（重试在 main.py）。

POST v1/images/generations 异步提交任务，GET v1/tasks/{id} 轮询结果。
"""

from __future__ import annotations

import asyncio
import json
import time
from collections.abc import Iterable

import aiohttp

from .error_text import (
    DrawInputError,
    content_rejected,
    error_detail,
    parse_error_body,
    read_error_body,
    sanitize_error_text,
)

_CONTENT_REJECTED = "这次出图请求未通过接口的内容审核。"
_TIMEOUT_FALLBACK = "这次出图超时了，未能及时拿到图片。"
_CONNECTION_FALLBACK = "连接绘图接口失败。"
_FAILURE_FALLBACK = "这次出图失败了，未能生成图片。"


class GenerateError(RuntimeError):
    """出图失败。retryable=True 表示换一次重试有机会成功（服务端抖动、连接中断）。"""

    def __init__(
        self,
        message: str,
        retryable: bool = False,
        *,
        http_status: int | None = None,
        content_rejected: bool = False,
        public_message: str = "",
    ):
        super().__init__(message)
        self.http_status = http_status
        self.content_rejected = content_rejected
        self.public_message = public_message
        self.retryable = retryable and not content_rejected


def explain_error(code: int, body: str) -> str:
    """把接口报错翻译成人话，方便直接回给用户。"""
    return _explain_detail(code, error_detail(*parse_error_body(body), limit=0))


def _explain_detail(code: int, msg: str) -> str:
    if not msg:
        return f"接口返回 HTTP {code}。"
    if "steps must be in" in msg:
        return f"步数超出该模型允许范围（{msg}）。检查配置里的「步数区间」是否与模型匹配"
    if "guidance must be in" in msg:
        return f"引导系数超出范围（{msg}），该模型的实际范围可能比当前配置更窄"
    if "size" in msg and ("must" in msg or "invalid" in msg or "range" in msg):
        return f"尺寸不合法（{msg}），试试 1024x1024 或 832x1216"
    return f"接口返回 {code}：{msg}"


async def _http_error(response: aiohttp.ClientResponse, api_key: str) -> GenerateError:
    status = response.status
    payload, raw_text = parse_error_body(await read_error_body(response))
    rejected = content_rejected(payload, raw_text)
    detail = error_detail(payload, raw_text, secrets=(api_key,))
    return GenerateError(
        _CONTENT_REJECTED if rejected else _explain_detail(status, detail),
        retryable=status >= 500 or status in (408, 429),
        http_status=status,
        content_rejected=rejected,
    )


def describe_draw_failure(error: Exception, secrets: Iterable[str] | None = None) -> str:
    """仅透传已知的校验提示和接口错误，隐藏下载地址与内部异常。"""
    if isinstance(error, DrawInputError):
        return sanitize_error_text(error, secrets, hide_urls=True) or _FAILURE_FALLBACK
    if isinstance(error, TimeoutError):
        return sanitize_error_text(error, secrets, hide_urls=True) or _TIMEOUT_FALLBACK
    if isinstance(error, GenerateError):
        if error.content_rejected:
            return _CONTENT_REJECTED
        text = sanitize_error_text(error, secrets, hide_urls=True)
        if text:
            return text
        if error.http_status is not None:
            return f"这次出图失败，接口返回了 HTTP {error.http_status}。"
        return _FAILURE_FALLBACK
    if isinstance(error, aiohttp.ClientError):
        return sanitize_error_text(error, secrets, hide_urls=True) or _CONNECTION_FALLBACK
    return _FAILURE_FALLBACK


async def submit_and_wait(
    session: aiohttp.ClientSession,
    api_url: str,
    api_key: str,
    payload: dict,
    deadline: float,
    timeout_seconds: int,
) -> str:
    """提交异步任务并轮询结果，返回图片 URL。

    deadline 是 time.monotonic() 的绝对截止时刻。超时前主动抛 TimeoutError，
    给出「排队太久」这种能看懂的话，而不是等框架砍掉后吐一坨 traceback。
    """
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }

    async with session.post(
        f"{api_url}v1/images/generations",
        headers={**headers, "X-ModelScope-Async-Mode": "true"},
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
    ) as resp:
        if resp.status >= 400:
            raise await _http_error(resp, api_key)
        task = await resp.json()
        task_id = task.get("task_id")
        if not task_id:
            if content_rejected(task):
                raise GenerateError(_CONTENT_REJECTED, content_rejected=True)
            detail = error_detail(task, secrets=(api_key,), limit=200)
            raise GenerateError(
                f"提交后未拿到 task_id：{detail}" if detail else "提交后未拿到 task_id。", retryable=True
            )

    short_id = sanitize_error_text(task_id, (api_key,), hide_urls=True)[:8]
    delay, max_delay = 1, 8

    while True:
        remain = deadline - time.monotonic()
        if remain <= 0:
            raise TimeoutError(
                f"等了 {timeout_seconds} 秒还没出图（任务 {short_id}），"
                f"魔搭那边排队太久。过一会儿再试，或者把步数调低一点会快些"
            )

        async with session.get(
            f"{api_url}v1/tasks/{task_id}",
            headers={**headers, "X-ModelScope-Task-Type": "image_generation"},
        ) as r:
            if r.status >= 400:
                error = await _http_error(r, api_key)
                if not error.retryable:
                    raise error
                # 临时错误继续查询同一个任务。
                data = {}
            else:
                data = await r.json()

        status = data.get("task_status")
        if status == "SUCCEED":
            images = data.get("output_images") or []
            if not images:
                raise GenerateError("任务成功但没有返回图片地址", retryable=True)
            return images[0]
        if status == "FAILED":
            if content_rejected(data):
                raise GenerateError(_CONTENT_REJECTED, content_rejected=True)
            err = error_detail(data, secrets=(api_key,))
            raise GenerateError(
                f"生成失败：{err or '未知原因'}",
                retryable=True,
            )

        await asyncio.sleep(min(delay, max(remain, 0)) or delay)
        delay = min(delay * 2, max_delay)
