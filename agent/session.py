"""会话状态：消息历史、工作目录、用量统计，以及构造中立消息的辅助函数。"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List

from providers.base import LLMResponse


@dataclass
class Session:
    working_dir: str
    messages: List[Dict[str, Any]] = field(default_factory=list)
    turn_count: int = 0
    usage_tokens: int = 0

    def add_user_text(self, text: str) -> None:
        self.messages.append({"role": "user", "content": text})

    def add_assistant(self, resp: LLMResponse) -> None:
        """把模型响应重建为中立的 assistant 消息（text + tool_use 块）追加进历史。"""
        blocks: List[Dict[str, Any]] = []
        if resp.text:
            blocks.append({"type": "text", "text": resp.text})
        for call in resp.tool_calls:
            blocks.append(
                {
                    "type": "tool_use",
                    "id": call.id,
                    "name": call.name,
                    "input": call.arguments,
                }
            )
        self.messages.append({"role": "assistant", "content": blocks})

    def add_tool_result(self, tool_use_id: str, content: str, is_error: bool) -> None:
        """工具结果作为 user 角色的 tool_result 块回喂（Anthropic 约定）。"""
        self.messages.append(
            {
                "role": "user",
                "content": [
                    {
                        "type": "tool_result",
                        "tool_use_id": tool_use_id,
                        "content": content,
                        "is_error": is_error,
                    }
                ],
            }
        )