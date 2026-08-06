from __future__ import annotations

from typing import Callable, Optional

from providers.base import LLMProvider
from tools.base import ToolRegistry
from .session import Session

# 审批回调：给一个 (tool_name, arguments) 返回 True/False 是否放行。
ApprovalFn = Callable[[str, dict], bool]


def run_agent(
    task: str,
    provider: LLMProvider,
    registry: ToolRegistry,
    session: Session,
    system_prompt: str,
    approval_fn: Optional[ApprovalFn] = None,
    on_text: Optional[Callable[[str], None]] = None,        # 接收 str 类型的参数，且没有返回值
    on_tool: Optional[Callable[[str, dict], None]] = None,
    max_turns: int = 50,
) -> str:
    session.add_user_text(task)

    for _ in range(max_turns):
        session.turn_count += 1
        resp = provider.chat(
            system = system_prompt,
            messages = session.messages,
            tools = registry.schemas()
        )

        session.usage_tokens += resp.usage.get("total", 0)
        session.add_assistant(resp)

        if resp.text and on_text:
            on_text(resp.text)

        # 没有工具调用，模型认为任务完成，结束循环
        if not resp.tool_calls:
            return resp.text

        # 逐个执行工具调用
        for call in resp.tool_calls:
            if on_tool:
                on_tool(call.name, call.arguments)

            tool = registry.get(call.name) if registry.has(call.name) else None
            need_approval = tool is not None and tool.side_effect and approval_fn is not None
            if need_approval and not approval_fn(call.name, call.arguments):
                session.add_tool_result(call.id, "用户拒绝执行该操作", is_error=True)
                continue

            result = registry.execute(call.name, call.arguments, session)
            session.add_tool_result(call.id, result.as_content(), result.is_error)

    return "已达到最大回合数（{}），任务可能未完成。".format(max_turns)