"""/mdi 命令行参数解析。"""

from __future__ import annotations

from typing import Any

COMMAND_NAME = "mdi"

CMD_FLAGS: dict[str, str] = {
    "-s": "size", "--size": "size",
    "-a": "aspect", "--aspect": "aspect", "--ratio": "aspect",
    "-n": "steps", "--steps": "steps",
    "-c": "guidance", "--cfg": "guidance", "--guidance": "guidance",
    "-d": "seed", "--seed": "seed",
    "--neg": "negative_prompt",
}


def parse_command(text: str, flags: dict[str, str] | None = None) -> tuple[str, dict]:
    """解析 /mdi 后面的参数，返回 (提示词, 参数覆盖项)。"""
    flags = flags if flags is not None else CMD_FLAGS
    parts = (text or "").split()
    if parts and parts[0].removeprefix("/") == COMMAND_NAME:
        parts = parts[1:]

    opts: dict[str, Any] = {}
    words: list[str] = []
    i = 0
    while i < len(parts):
        tok = parts[i]
        if tok in flags and i + 1 < len(parts):
            key = flags[tok]
            val: Any = parts[i + 1]
            if key in ("steps", "seed"):
                try:
                    val = int(val)
                except ValueError:
                    val = 0 if key == "steps" else -1
            elif key == "guidance":
                try:
                    val = float(val)
                except ValueError:
                    val = 0
            opts[key] = val
            i += 2
        else:
            words.append(tok)
            i += 1
    return " ".join(words).strip(), opts
