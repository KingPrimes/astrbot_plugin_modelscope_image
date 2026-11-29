"""魔搭公开模型目录的查询和字段转换。"""

from __future__ import annotations

from urllib.parse import urlsplit

import aiohttp

from .constants import MODEL_ID_RE

CATALOG_URL = "https://www.modelscope.cn/api/v1/dolphin/models"
VERSIONS_URL = "https://www.modelscope.cn/api/v1/muse/predict/unauth/defaultTemplateV2"
CATALOG_PAGE_SIZE = 24


def model_id(record: dict) -> str:
    owner = str(record.get("Path") or "").strip()
    name = str(record.get("Name") or "").strip()
    identifier = f"{owner}/{name}"
    return identifier if MODEL_ID_RE.fullmatch(identifier) else ""


async def search_catalog(
    query: str,
    *,
    page: int = 1,
    page_size: int = 20,
    filters: dict[str, str] | None = None,
) -> tuple[list[dict], bool]:
    payload = {
        "PageSize": page_size,
        "PageNumber": page,
        "SortBy": "Default",
        "Target": "",
        "SingleCriterion": [],
        "Name": query,
        "Criterion": [
            {"category": key, "predicate": "contains", "values": [value]}
            for key, value in (filters or {}).items()
        ],
    }
    timeout = aiohttp.ClientTimeout(total=15)
    async with (
        aiohttp.ClientSession(timeout=timeout) as session,
        session.put(CATALOG_URL, json=payload, headers={"Accept": "application/json"}) as response,
    ):
        response.raise_for_status()
        body = await response.json()

    try:
        result = body["Data"]["Model"]
        models = result["Models"]
        total = result["TotalCount"]
    except (KeyError, TypeError) as exc:
        raise ValueError("魔搭模型目录返回了无法识别的数据") from exc
    if body.get("Success") is False or not isinstance(models, list) or not isinstance(total, int):
        raise ValueError("魔搭模型目录返回了无法识别的数据")
    return [record for record in models if isinstance(record, dict)], page * page_size < total


async def image_model_versions() -> list[dict]:
    timeout = aiohttp.ClientTimeout(total=10)
    async with (
        aiohttp.ClientSession(timeout=timeout) as session,
        session.get(VERSIONS_URL, headers={"Accept": "application/json"}) as response,
    ):
        response.raise_for_status()
        body = await response.json()
    try:
        rows = body["Data"]["data"]["IMAGE"]["supportSDVersionList"]
    except (KeyError, TypeError) as exc:
        raise ValueError("魔搭模型目录返回了无法识别的版本信息") from exc
    if not isinstance(rows, list):
        raise ValueError("魔搭模型目录返回了无法识别的版本信息")
    return [
        {
            "family_name": str(row.get("label") or row.get("value") or ""),
            "version": row["sub_value"],
            "version_name": str(row.get("sub_label") or row["sub_value"]),
        }
        for row in rows
        if isinstance(row, dict) and isinstance(row.get("sub_value"), str) and row["sub_value"]
    ]


def _cover_url(muse: dict) -> str:
    for version in muse.get("versions") or []:
        if not isinstance(version, dict):
            continue
        for cover in version.get("coverImages") or []:
            url = cover.get("url") if isinstance(cover, dict) else None
            if not isinstance(url, str):
                continue
            try:
                parts = urlsplit(url)
            except ValueError:
                continue
            host = parts.hostname or ""
            if parts.scheme == "https" and (host == "modelscope.cn" or host.endswith(".modelscope.cn")):
                return url
    return ""


def image_model_card(record: dict, model_type: str) -> dict | None:
    """把指定类型的文生图模型转成工作台卡片。"""
    if str(record.get("AigcType") or "").casefold() != model_type.casefold():
        return None
    support = record.get("SupportInference")
    if support != "txt2img":
        tasks = record.get("Tasks") or []
        if support or not any(
            isinstance(task, dict) and task.get("Name") == "text-to-image-synthesis"
            for task in tasks
        ):
            return None

    return model_card(record)


def model_card(record: dict) -> dict | None:
    identifier = model_id(record)
    if not identifier:
        return None
    muse = record.get("MuseInfo")
    muse = muse if isinstance(muse, dict) else {}
    model = muse.get("model")
    model = model if isinstance(model, dict) else {}
    version = str(record.get("SubVisionFoundation") or muse.get("stableDiffusionSubVersion") or "")
    family = str(muse.get("stableDiffusionVersion") or "")
    return {
        "model_id": identifier,
        "name": str(model.get("showName") or record.get("ChineseName") or record["Name"]),
        "cover_url": _cover_url(muse),
        "family": family,
        "family_name": str(muse.get("stableDiffusionVersionDesc") or family or version),
        "version": version,
        "version_name": str(muse.get("stableDiffusionSubVersionDesc") or version),
        "downloads": record.get("Downloads", 0),
    }
