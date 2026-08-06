"""命令行入口：一个简单的 REPL。

用法：
    export ANTHROPIC_API_KEY=sk-...
    python main.py                # 在当前目录作为工作目录
    python main.py --dir ./myproj # 指定工作目录

在提示符下输入任务，Agent 会自主调用工具完成；输入 /exit 退出。
"""

from __future__ import annotations

import argparse
import os
import sys

from rich.console import Console
from rich.panel import Panel

# 控制台美化
from rich.console import Console
from rich.panel import Panel

from agent.loop import run_agent
from agent.prompts import SYSTEM_PROMPT
from agent.session import Session
from providers.claude import ClaudeProvider
from tools.base import ToolRegistry
from tools.fs import ReadFileTool
from tools.shell import BashTool

console = Console()         # 实例化控制台对象

# 工具注册
def build_registry() -> ToolRegistry:
    registry = ToolRegistry()
    registry.register(ReadFileTool())
    registry.register(BashTool())
    return registry

def make_approval_fn():
    def approve(name: str, arguments: dict) -> bool:
        console.print(
            Panel(
                "工具: [bold]{}[/bold]\n参数: {}".format(name, arguments),
                title="[yellow]需要批准[/yellow]",
                border_style="yellow",
            )
        )
        ans = console.input("允许执行？[y/N]").strip().lower()
        return ans in("y", "yes")

    return approve


def on_text(text: str) -> None:
    console.print(Panel(text, title="[green]Assistant[/green]", border_style="green"))

def on_tool(name: str, arguments: dict) -> None:
    console.print("[dim]⚙  调用工具 {}({})[/dim]".format(name, arguments))


def main() -> None:
    # 命令行参数解析
    parser = argparse.ArgumentParser(description="MCP Coding Agent")
    parser.add_argument("--dir", default=".", help="工作目录（默认当前目录）")
    parser.add_argument("--model", default="claude-sonnet-4.5", help="Claude 模型名")
    args = parser.parse_args()

    if not os.environ.get("ANTHROPIC_API_KEY"):
        console.print("[red]请先设置环境变量 ANTHROPIC_API_KEY[/red]")
        sys.exit(1)

    working_dir = os.path.relpath(args.dir)
    provider = ClaudeProvider(model=args.model)
    registry = build_registry()
    approval_fn = make_approval_fn()

    console.print(
        Panel(
            "工作目录: {}\n模型: {}\n输入任务开始，/exit 退出".format(working_dir, args.model),
            title="[cyan]Coding Agent[/cyan]",
            border_style="cyan",
        )
    )

    # Agent Loop
    while True:
        try:
            task = console.input("[bold cyan]你> [/bold cyan]").strip()
        except (EOFError, KeyboardInterrupt):
            console.print("\n再见")
            break

        # 退出
        if not task:
            continue
        if task in ("/exit", "/quit"):
            break

        # 每个任务开一个新 session（MVP 不做跨任务记忆）
        session = Session(working_dir=working_dir)
        try:
            final = run_agent(
                task=task,
                provider=provider,
                registry=registry,
                session=session,
                system_prompt=SYSTEM_PROMPT,
                approval_fn=approval_fn,
                on_text=on_text,
                on_tool=on_tool,
            )
        except KeyboardInterrupt:
            console.print("\n[yellow]已中断当前任务。[/yellow]")
            continue
        except Exception as e:
            console.print("[red]出错: {}[/red]".format(e))
            continue

        console.print(
            "[dim]—— 回合 {} · 累计 tokens {} ——[/dim]".format(
                session.turn_count, session.usage_tokens
            )
        )

if __name__ == '__main__':
    main()