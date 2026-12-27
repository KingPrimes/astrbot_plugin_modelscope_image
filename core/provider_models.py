"""读取各绘图接口的模型目录。"""

from __future__ import annotations

import json
from urllib.parse import urlsplit, urlunsplit

import aiohttp

from .error_text import error_detail, parse_error_body, read_error_body
from .providers import IMAGIFLY_TIERS

_MAX_PAGE_BYTES = 4 * 1024 * 1024


async def list_provider_models(
    api_url: str, api_key: str, protocol: str, models_path: str, page_token: str = "",
) -> dict:
    base = urlsplit(api_url)
    prefix = base.path.rstrip("/")
    if prefix.rsplit("/", 1)[-1] in {"v1", "v1beta"}:
        prefix = prefix.rsplit("/", 1)[0]
    url = urlunsplit(base._replace(path=prefix + models_path))
    if base.hostname == "generativelanguage.googleapis.com":
        headers = {"x-goog-api-key": api_key}
    else:
        headers = {"Authorization": f"Bearer {api_key}"}
        if models_path == "/v1beta/models" or protocol == "gemini":
            headers["x-goog-api-key"] = api_key
    timeout = aiohttp.ClientTimeout(total=12, sock_connect=5)
    async with (
        aiohttp.ClientSession(timeout=timeout) as session,
        session.get(url, headers=headers, allow_redirects=False,
                    params={"pageToken": page_token} if page_token else None) as response,
    ):
        if response.status in {404, 405, 501}:
            raise ValueError("该接口未提供所选模型列表，请手动填写模型 ID。")
        if not 200 <= response.status < 300:
            payload, raw_text = parse_error_body(await read_error_body(response))
            detail = error_detail(payload, raw_text, secrets=(api_key, page_token), limit=240)
            message = f"获取模型失败（HTTP {response.status}），可手动填写模型 ID。"
            if detail:
                message = f"获取模型失败（HTTP {response.status}）：{detail}。可手动填写模型 ID。"
            raise ValueError(message)
        body = bytearray()
        async for chunk in response.content.iter_chunked(64 * 1024):
            body.extend(chunk)
            if len(body) > _MAX_PAGE_BYTES:
                raise ValueError("模型列表过大，可手动填写模型 ID。")

    try:
        payload = json.loads(body)
    except ValueError as exc:
        raise ValueError("接口返回的模型列表格式无效，可手动填写模型 ID。") from exc
    if not isinstance(payload, dict):
        raise ValueError("接口返回的模型列表格式无效，可手动填写模型 ID。")
    imagifly = protocol == "imagifly"
    records = payload.get("models" if imagifly else "data")
    id_field = "id"
    if not imagifly and not isinstance(records, list):
        records, id_field = payload.get("models"), "name"
    if not isinstance(records, list):
        raise ValueError("接口返回的模型列表格式无效，可手动填写模型 ID。")

    models: dict[str, dict] = {}
    for record in records:
        if not isinstance(record, dict) or not isinstance(record.get(id_field), str):
            continue
        identifier = record[id_field].strip()
        if id_field == "name" or protocol == "gemini":
            identifier = identifier.removeprefix("models/")
        if identifier and len(identifier) <= 200:
            label = record.get("label" if imagifly else "displayName")
            item: dict = {"id": identifier, "label": label[:200] if isinstance(label, str) else ""}
            if imagifly:
                limit = record.get("referenceImageLimit")
                if type(limit) is int and limit >= 0:
                    item["reference_limit"] = limit
                tiers = record.get("resolutionTiers")
                if isinstance(tiers, list):
                    item["tiers"] = [tier for tier in tiers if tier in IMAGIFLY_TIERS]
                if type(record.get("supportsSteps")) is bool:
                    item["supports_steps"] = record["supportsSteps"]
            models.setdefault(identifier, item)
    token = payload.get("nextPageToken")
    return {
        "items": [models[identifier] for identifier in sorted(models, key=str.casefold)],
        "next_page_token": token if isinstance(token, str) and len(token) <= 2048 else "",
    }
