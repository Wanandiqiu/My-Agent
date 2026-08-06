"""工具系统基础：Tool 抽象 + 注册表。

新增一个工具 = 写一个 Tool 子类（定义 name / description / Params / run），
注册进 Registry 即可自动生成 schema、被模型调用、被调度执行。
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Dict, List, Type

from pydantic import BaseModel

@dataclass
class ToolResult:
    """工具执行结果。error 非空表示失败——注意：失败不抛异常中断循环，
        而是把 error 作为 tool_result 回喂给模型，让它自己读懂并纠错。"""
    output: str = ""
    error: str = ""

    @property
    def is_error(self) -> bool:
        return bool(self.error)

    def as_content(self) ->str:
        return self.error if self.error else self.output


class Tool(ABC):
    name: str = ""
    description: str = ""
    Params: Type[BaseModel]
    side_effect: bool = False       # True 表示有副作用 (写文件、执行命令) 需要审批

    @abstractmethod
    def run(self, params: BaseModel, ctx: Any) -> ToolResult:
        raise NotImplementedError

    def to_schema(self) -> Dict[str, Any]:
        """从 pydantic 模型自动生成 Anthropic tool schema。"""
        return {
            "name": self.name,
            "description": self.description,
            "input_schema": self.Params.model_json_schema(),
        }


class ToolRegistry:
    # 构造
    def __init__(self) -> None:
        self._tools: Dict[str, Tool] = {}

    def register(self, tool: Tool) -> None:
        self._tools[tool.name] = tool

    def get(self, name: str) -> Tool:
        # 根据工具名查找工具
        return self._tools[name]

    def has(self, name: str) -> bool:
        return name in self._tools

    def schemas(self) -> List[Dict[str, Any]]:
        return [t.to_schema() for t in self._tools.values()]

    def execute(self, name: str, raw_args: Dict[str, Any], ctx: Any) -> ToolResult:
        if name not in self._tools:
            return ToolResult(error="未知工具: {}".format(name))
        tool = self._tools[name]

        try:
            params = tool.Params(**raw_args)    # 解包，把大模型给的 Dict 转为工具可读取的字段
        except Exception as e:
            return ToolResult(error="参数校验失败: {}".format(e))

        return tool.run(params, ctx)