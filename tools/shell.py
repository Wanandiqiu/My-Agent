"""bash 工具：带超时和输出截断，side_effect=True 需审批"""

from __future__ import annotations

import subprocess
from typing import Any

from pydantic import BaseModel, Field

from .base import Tool, ToolResult

TIMEOUT_SEC = 120
MAX_OUTPUT_CHARS = 10000

class BashParam(BaseModel):
    command: str = Field(description="要执行的 shell 命令")


class BashTool(Tool):
    name = "bash"
    description = (
        "在工作目录下执行一条 shell 命令并返回 stdout/stderr。"
        "用于运行测试、查看目录、构建等。命令有超时限制，输出过长会被截断。"
    )
    Params = BashParam
    side_effect = True

    def run(self, params: BashParam, ctx: Any):
        try:
            proc = subprocess.run(
                params.command,
                shell=True,
                cwd=ctx.working_dir,
                capture_output=True,
                text=True,
                timeout=TIMEOUT_SEC,
            )
        except subprocess.TimeoutExpired:
            return ToolResult(error="命令超时（>{}s）: {}".format(TIMEOUT_SEC, params.command))
        except Exception as e:
            return ToolResult(error="执行失败: {}".format(e))

        out = proc.stdout or ""
        err = proc.stderr or ""
        combined = out
        if err:
            combined += ("\n[stderr]\n" + err) if combined else err
        if len(combined) > MAX_OUTPUT_CHARS:
            head = combined[: MAX_OUTPUT_CHARS // 2]
            tail = combined[-MAX_OUTPUT_CHARS // 2:]
            combined = head + "\n... [输出过长已截断] ...\n" + tail

        combined = "退出码: {}\n{}".format(proc.returncode, combined)
        # 退出码非 0 不算工具"失败"，仍作为正常结果回喂，让模型据此判断
        return ToolResult(output=combined)