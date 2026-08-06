"""Claude (Anthropic) 适配器。

把中立消息格式翻译成 Anthropic Messages API 的请求，再把返回翻译回中立的
LLMResponse。中立格式的 content block 结构刻意贴近 Anthropic 的形状，所以这里
几乎是透传；未来写 OpenAI 适配器时，翻译的活儿会集中在那个文件里。

中立消息格式约定（session 里存的就是这个）:
    {"role": "user"|"assistant", "content": <str 或 block 列表>}
  block 可能是:
    {"type": "text", "text": "..."}
    {"type": "tool_use", "id": "...", "name": "...", "input": {...}}
    {"type": "tool_result", "tool_use_id": "...", "content": "...", "is_error": bool}
"""
from __future__ import annotations

import os
from typing import Any, Dict, List, Optional, cast

from anthropic import Anthropic
from anthropic.types import TextBlock, ToolUseBlock

from .base import LLMProvider, LLMResponse, ToolCall


class ClaudeProvider(LLMProvider):
    def __init__(
        self,
        model: str = "claude-sonnet-4-5",
        api_key: Optional[str] = None,
        max_tokens: int = 4096,
    ):
        self.model = model
        self.max_tokens = max_tokens
        # 优先用显式传入的 key，否则读环境变量 ANTHROPIC_API_KEY
        self.client = Anthropic(api_key=api_key or os.environ.get("ANTHROPIC_API_KEY"))

    def chat(
        self,
        system: str,
        messages: List[Dict[str, Any]],
        tools: List[Dict[str, Any]],
    ) -> LLMResponse:
        resp = self.client.messages.create(
            model=self.model,
            max_tokens=self.max_tokens,
            system=system,
            messages=cast(Any, messages),
            tools=cast(Any, tools),
        )

        # Anthropic 的 content blocks 拆成中立的 text + tool_calls
        text_parts: List[str] = []
        tool_calls: List[ToolCall] = []
        for block in resp.content:
            if isinstance(block, TextBlock):
                text_parts.append(block.text)
            elif isinstance(block, ToolUseBlock):
                tool_calls.append(
                    ToolCall(
                        id=block.id,
                        name=block.name,
                        arguments=cast(Dict[str, Any], block.input),
                    )
                )

        return LLMResponse(
            text="".join(text_parts),
            tool_calls=tool_calls,
            stop_reason=resp.stop_reason or "end_turn",
            usage={
                "input": resp.usage.input_tokens,
                "output": resp.usage.output_tokens,
                "total": resp.usage.input_tokens + resp.usage.output_tokens,
            },
        )

    def raw_assistant_content(self, resp_blocks: Any) -> Any:
        """（预留）如需保存原始 assistant content 可用。"""
        return resp_blocks