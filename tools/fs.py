"""文件类工具。MVP 先只做 read_file，后续再加 write / edit / glob / grep。"""
from __future__ import annotations

import os
from typing import Any, Optional

from pydantic import BaseModel, Field

from .base import Tool, ToolResult

MAX_CHARS = 20000        # 单次读取的字符上限，防止爆上下文


def _safe_path(working_dir: str, path: str) -> Optional[str]:
    """把 path 解析到 working_dir 内，拒绝越界（../ 逃逸 / 绝对路径越界）。"""
    full = os.path.realpath(os.path.join(working_dir, path))
    root = os.path.realpath(working_dir)
    if full == root or full.startswith(root + os.sep):
        return full
    return None


class ReadFileParams(BaseModel):
    path: str = Field(description="相对于工作目录的文件路径，例如 src/main.py")


class ReadFileTool(Tool):
    name = "read_file"
    description = (
        "读取一个文本文件的内容，返回带行号的文本。用于查看代码或配置。"
        "路径相对于工作目录。文件过大时只返回前面一部分。"
    )
    Params = ReadFileParams
    side_effect = False

    def run(self, params: ReadFileParams, ctx: Any) -> ToolResult:
        full = _safe_path(ctx.working_dir, params.path)
        if full is None:
            return ToolResult(error="路径越界，只能访问工作目录内的文件: {}".format(params.path))
        if not os.path.isfile(full):
            return ToolResult(error="文件不存在: {}".format(params.path))
        try:
            with open(full, "r", encoding="utf-8", errors="replace") as f:
                content = f.read()
        except Exception as e:
            return ToolResult(error="读取失败: {}".format(e))

        truncated = False
        if len(content) > MAX_CHARS:
            content = content[:MAX_CHARS]
            truncated = True

        lines = content.splitlines()
        numbered = "\n".join(
            "{:>5}  {}".format(i + 1, line) for i, line in enumerate(lines)
        )
        if truncated:
            numbered += "\n... [内容过长已截断] ..."
        return ToolResult(output=numbered)