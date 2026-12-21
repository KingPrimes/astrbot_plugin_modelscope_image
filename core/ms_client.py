"""魔搭 ModelScope 图片推理 API 客户端：单次提交 + 轮询，不含重试策略（重试在 main.py）。

POST v1/images/generations 异步提交任务，GET v1/tasks/{id} 轮询结果。
"""

from __future__ import annotations

import asyncio
import json
import time

import aiohttp

_CONTENT_REJECTION = "input data may contain inappropriate content"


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
    try:
        payload = json.loads(body)
        err = payload.get("errors", payload)
        msg = err.get("message") if isinstance(err, dict) else str(err)
    except Exception:
        msg = body[:200]
    msg = str(msg or body[:200])

    if "steps must be in" in msg:
        return f"步数超出该模型允许范围（{msg}）。检查配置里的「步数区间」是否与模型匹配"
    if "guidance must be in" in msg:
        return f"引导系数超出范围（{msg}），该模型的实际范围可能比当前配置更窄"
    if "size" in msg and ("must" in msg or "invalid" in msg or "range" in msg):
        return f"尺寸不合法（{msg}），试试 1024x1024 或 832x1216"
    return f"接口返回 {code}：{msg}"


async def _http_error(response: aiohttp.ClientResponse) -> GenerateError:
    status = response.status
    body = await response.text()
    return GenerateError(
        explain_error(status, body),
        retryable=status >= 500 or status in (408, 429),
        http_status=status,
        content_rejected=_CONTENT_REJECTION in body.casefold(),
    )


def describe_draw_failure(error: Exception) -> str:
    """生成可发送给用户和 LLM 的错误摘要。"""
    if isinstance(error, TimeoutError):
        return "这次出图超时了，未能及时拿到图片。"
    if isinstance(error, GenerateError):
        if error.content_rejected:
            return "这次出图请求未通过接口的内容审核。"
        if error.public_message:
            return error.public_message
        if error.http_status is not None:
            return f"这次出图失败，接口返回了 HTTP {error.http_status}。"
        return str(error)
    if isinstance(error, aiohttp.ClientError):
        return "连接绘图接口失败。"
    return "这次出图失败了，未能生成图片。"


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
            raise await _http_error(resp)
        task = await resp.json()
        task_id = task.get("task_id")
        if not task_id:
            raise GenerateError(
                f"提交后未拿到 task_id：{str(task)[:200]}", retryable=True
            )

    short_id = str(task_id)[:8]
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
                error = await _http_error(r)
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
            err = data.get("errors") or data.get("message") or "未知原因"
            raise GenerateError(
                f"生成失败：{err}",
                retryable=True,
                content_rejected=_CONTENT_REJECTION in str(err).casefold(),
            )

        await asyncio.sleep(min(delay, max(remain, 0)) or delay)
        delay = min(delay * 2, max_delay)
