"""模型抽象层：定义中立的消息 / 响应格式和 Provider 接口。
封装不同模型后端，每个后端一个实现类

Agent Loop 只跟这里的中立格式打交道，完全不知道背后是 Claude 还是别的后端。
以后加 OpenAI 适配器时，只需再写一个 LLMProvider 子类，做入向/出向翻译即可。
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

@dataclass
class ToolCall:
    """模型发起的一次工具调用请求"""
    id: str
    name: str
    arguments: Dict[str, Any]


@dataclass
class LLMResponse:
    """一次模型调用的中立结果"""
    text: str
    tool_calls: List[ToolCall] = field(default_factory=list)        # 每个对象的 tool_calls 独立
    stop_reason: str = "end_turn"       # end_turn | tool_use | max_tokens
    usage: Dict[str, int] = field(default_factory=dict)

class LLMProvider(ABC):
    """所有模型后端的统一接口"""

    @abstractmethod
    def chat (
        self,
        system: str,
        messages: List[Dict[str, Any]],
        tools: List[Dict[str, Any]],
    ) -> LLMResponse:
        """发送一轮对话，返回中立格式的响应。

                messages 采用我们内部的中立格式（见 agent/session.py 里的构造），
                每个 Provider 负责把它翻译成自家 API 需要的形状。
                """
        raise NotImplementedError
