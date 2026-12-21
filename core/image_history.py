"""保留成功出图的原图、缩略图和实际生成参数。"""

from __future__ import annotations

import base64
import json
import re
import shutil
import tempfile
import threading
import time
from io import BytesIO
from pathlib import Path
from uuid import uuid4

from PIL import Image, ImageOps

from .constants import MAX_IMAGE_BYTES

HISTORY_PAGE_SIZES = (10, 20, 30, 50)
HISTORY_PAGE_SIZE = HISTORY_PAGE_SIZES[0]
HISTORY_MAX_ITEMS = 50
HISTORY_MAX_BYTES = 256 * 1024 * 1024
_ITEM_ID = re.compile(r"[0-9]{19}\.[a-f0-9]{32}")


class ImageHistory:
    def __init__(self, directory: Path) -> None:
        self.directory = directory
        self._lock = threading.Lock()

    def _entries(self) -> list[Path]:
        if not self.directory.is_dir():
            return []
        return sorted(
            (path for path in self.directory.iterdir()
             if _ITEM_ID.fullmatch(path.name) and not path.is_symlink()
             and not path.is_junction() and path.is_dir()),
            reverse=True,
        )

    def save(self, image_data: bytes | str, mime: str, source: str, prompt: str, params: dict) -> str:
        raw = base64.b64decode(image_data) if isinstance(image_data, str) else image_data
        created_at = time.time_ns()
        item_id = f"{created_at:019d}.{uuid4().hex}"
        metadata = {
            "id": item_id,
            "created_at": created_at // 1_000_000,
            "source": source,
            "mime": mime,
            "prompt": prompt,
            "params": params,
        }
        with self._lock:
            self.directory.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryDirectory(dir=self.directory) as work:
                staged = Path(work) / item_id
                staged.mkdir()
                with Image.open(BytesIO(raw), formats=("PNG", "JPEG", "WEBP")) as image:
                    if image.width * image.height > 16_777_216:
                        raise ValueError("图片分辨率超过历史存档上限")
                    ImageOps.exif_transpose(image, in_place=True)
                    image.thumbnail((400, 400))
                    image.save(staged / "thumbnail.webp", quality=78)
                (staged / "original").write_bytes(raw)
                (staged / "metadata.json").write_text(
                    json.dumps(metadata, ensure_ascii=False), encoding="utf-8"
                )
                staged.replace(self.directory / item_id)

            size = 0
            for count, path in enumerate(self._entries(), start=1):
                size += sum(file.stat().st_size for file in path.iterdir() if file.is_file())
                if count > HISTORY_MAX_ITEMS or size > HISTORY_MAX_BYTES:
                    shutil.rmtree(path)
        return item_id

    def page(self, page: int, page_size: int = HISTORY_PAGE_SIZE) -> dict:
        if type(page_size) is not int or page_size not in HISTORY_PAGE_SIZES:
            raise ValueError("每页图片数量无效。")
        with self._lock:
            entries = []
            for path in self._entries():
                try:
                    item = json.loads((path / "metadata.json").read_text(encoding="utf-8"))
                    summary = {key: item[key] for key in ("created_at", "source")}
                    summary["id"] = path.name
                    summary["size"] = item["params"].get("size", "")
                except (FileNotFoundError, KeyError, TypeError, AttributeError, ValueError):
                    continue
                if (path / "thumbnail.webp").is_file() and (path / "original").is_file():
                    entries.append((path, summary))
            total = len(entries)
            pages = max(1, (total + page_size - 1) // page_size)
            page = max(1, min(page, pages))
            offset = (page - 1) * page_size
            items = []
            for path, summary in entries[offset : offset + page_size]:
                thumbnail = (path / "thumbnail.webp").read_bytes()
                items.append({**summary, "thumbnail_b64": base64.b64encode(thumbnail).decode("ascii")})
            return {"items": items, "page": page, "pages": pages, "total": total, "page_size": page_size}

    def _entry(self, item_id: str) -> Path:
        if not _ITEM_ID.fullmatch(item_id):
            raise FileNotFoundError
        path = self.directory / item_id
        if path.is_symlink() or path.is_junction():
            raise FileNotFoundError
        return path

    def delete(self, ids: list[str]) -> dict:
        """先校验整批 ID，再逐项删除。已被其他会话删除或自动清理的记录单独统计。"""
        if (not isinstance(ids, list) or not 1 <= len(ids) <= HISTORY_MAX_ITEMS
                or any(not isinstance(key, str) or not _ITEM_ID.fullmatch(key) for key in ids)):
            raise ValueError("请选择有效的历史图片。")
        result: dict[str, list[str]] = {"deleted": [], "missing": [], "failed": []}
        with self._lock:
            if self.directory.is_symlink() or self.directory.is_junction():
                raise OSError("图片历史目录不能是链接。")
            for key in dict.fromkeys(ids):
                try:
                    path = self._entry(key)
                    if not path.is_dir():
                        raise FileNotFoundError
                    shutil.rmtree(path)
                except FileNotFoundError:
                    result["missing"].append(key)
                except OSError:
                    result["failed"].append(key)
                else:
                    result["deleted"].append(key)
        return result

    def read_original(self, item_id: str) -> bytes:
        with self._lock:
            original = self._entry(item_id) / "original"
            if original.is_symlink():
                raise FileNotFoundError
            with original.open("rb") as file:
                return file.read(MAX_IMAGE_BYTES + 1)

    def read(self, item_id: str) -> dict:
        with self._lock:
            path = self._entry(item_id)
            item = json.loads((path / "metadata.json").read_text(encoding="utf-8"))
            raw = (path / "original").read_bytes()
            return {**item, "id": item_id, "image_b64": base64.b64encode(raw).decode("ascii")}
