from __future__ import annotations

import os
import re
import subprocess
import sys
from datetime import datetime, timedelta, timezone
from html import escape
from urllib.parse import quote

import yaml

CHANGE_TYPES = {
    "feat": "新功能",
    "fix": "问题修复",
    "perf": "性能优化",
    "refactor": "重构",
    "docs": "文档",
    "test": "测试",
    "build": "构建与依赖",
    "ci": "持续集成与发布",
    "chore": "维护",
    "style": "代码格式",
    "revert": "回滚",
    "other": "其他改动",
}
CONVENTIONAL_COMMIT = re.compile(r"^([a-z]+)(?:\([^()]*\))?!?:\s+(.+)$", re.IGNORECASE)


def git(*args: str, check: bool = True) -> str:
    return subprocess.run(
        ("git", *args), check=check, capture_output=True, text=True, encoding="utf-8"
    ).stdout.strip()


def markdown_text(text: str) -> str:
    return re.sub(r"([\\`*_\[\]])", r"\\\1", escape(text, quote=False))


def render_notes(tag: str, commit: str, repo_url: str) -> str:
    metadata = yaml.safe_load(git("show", f"{commit}:metadata.yaml"))
    plugin_version = str(metadata["version"])
    if plugin_version.removeprefix("v") != tag.removeprefix("v"):
        raise SystemExit(f"标签 {tag} 与 metadata.yaml 的插件版本 {plugin_version} 不一致。")

    name = markdown_text(metadata.get("display_name") or metadata["name"])
    author = markdown_text(metadata["author"])
    author_url = f"{repo_url.rsplit('/', 2)[0]}/{quote(metadata['author'], safe='')}"
    repo_name = markdown_text(metadata["name"])
    release_date = datetime.now(timezone(timedelta(hours=8))).date()
    tag_path = quote(tag, safe="")
    readme_url = f"{repo_url}/blob/{tag_path}/README.md"
    previous_tag = git(
        "describe", "--tags", "--abbrev=0", "--match", "v*", f"{commit}^", check=False
    )
    revision_range = f"{previous_tag}..{commit}" if previous_tag else commit
    compare_url = (
        f"{repo_url}/compare/{quote(previous_tag, safe='')}...{tag_path}"
        if previous_tag
        else f"{repo_url}/commits/{tag_path}"
    )

    changes: dict[str, list[str]] = {kind: [] for kind in CHANGE_TYPES}
    for line in git("log", "--no-merges", "--format=%H%x00%s", revision_range).split("\n"):
        if not line:
            continue
        sha, subject = line.split("\0", 1)
        match = CONVENTIONAL_COMMIT.match(subject)
        kind = match[1].lower() if match else "other"
        change = markdown_text(subject) if subject else "无提交说明"
        changes.get(kind, changes["other"]).append(
            f"- {change} · [`{sha[:7]}`]({repo_url}/commit/{sha})"
        )

    sections = [
        f"# {name} {markdown_text(tag)} 发布说明",
        "\n".join(
            (
                f"- **发布日期** {release_date}",
                f"- **作者** [{author}]({author_url})",
                f"- **许可证** [AGPL-3.0]({repo_url}/blob/{tag_path}/LICENSE)",
                f"- **仓库** [{repo_name}]({metadata['repo']})",
                f"- **兼容版本** AstrBot `{metadata['astrbot_version']}`",
                f"- **提交** [`{commit[:7]}`]({repo_url}/commit/{commit})",
            )
        ),
        "## 简介",
        markdown_text(metadata["desc"]),
        "## 本次变更明细",
        f"对比范围为 {markdown_text(previous_tag)} 到 {markdown_text(tag)}。"
        if previous_tag
        else "此版本的变更明细来自标签可达的提交。",
    ]
    for kind, title in CHANGE_TYPES.items():
        if entries := changes[kind]:
            sections.extend((f"### {title}", "\n".join(entries)))
    if not any(changes.values()):
        sections.append("这个版本没有新增的非合并提交。")

    contributors = []
    for row in git(
        "shortlog", "--summary", "--numbered", "--no-merges", revision_range
    ).splitlines():
        count, author_name = row.strip().split("\t", 1)
        contributors.append(f"- {markdown_text(author_name)}（{count} 次提交）")
    if contributors:
        sections.extend(("## 参与贡献", "\n".join(contributors)))

    sections.extend(
        (
            "## 安装与更新",
            "- 在 Assets 下载 `Source code (zip)` 并解压，将包含 `main.py` 和 `metadata.yaml` 的目录"
            f"放到 AstrBot 的 `data/plugins/{metadata['name']}`，然后重载插件或重启 AstrBot。\n"
            f"- [查看安装与配置说明]({readme_url}#安装与配置)。",
            "## 使用方式",
            f"[查看 AI 出图、`/mdi` 命令和工作台的用法]({readme_url}#使用方式)。",
            "## 贡献 / 反馈",
            f"[提交 Issue]({repo_url}/issues) · [提交 Pull Request]({repo_url}/pulls)",
            "## 完整变更日志",
            f"[查看完整变更日志]({compare_url})",
        )
    )
    return "\n\n".join(sections) + "\n"


if __name__ == "__main__":
    repository_url = f"{os.environ['GITHUB_SERVER_URL']}/{os.environ['GITHUB_REPOSITORY']}"
    sys.stdout.write(
        render_notes(os.environ["GITHUB_REF_NAME"], git("rev-parse", "HEAD"), repository_url)
    )
