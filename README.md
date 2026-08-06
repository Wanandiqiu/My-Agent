# 从零实现一个 AI Coding Agent —— 架构设计文档

> 参考 Claude Code 的架构，用 Python 实现一个可切换多模型后端的编码智能体（Coding Agent）。
> 目标读者：有一定 AI 应用经验、想深入 Agent 架构与工程细节的开发者。

---

## 0. 项目定位与学习目标

你要造的不是"又一个套壳 ChatGPT"，而是一个能**自主读写文件、执行命令、循环推进任务直到完成**的编码智能体。它和普通对话应用最本质的区别在于：

- **对话应用**：一问一答，模型输出文本，人类执行。
- **Coding Agent**：模型输出"我要调用哪个工具"，程序真正执行工具，把结果回喂给模型，模型据此决定下一步——形成闭环，直到任务完成。

做完这个项目你会真正掌握的能力：

1. **Agent Loop（智能体主循环** 的设计与实现——这是所有 Agent 框架的心脏。
2. **Tool Use / Function Calling** 的完整链路：定义、调度、执行、错误处理、结果回喂。
3. **多模型抽象层**：屏蔽 Claude / OpenAI / 本地模型的差异，做到一行配置切换后端。
4. **上下文工程**：窗口管理、历史压缩、文件内容注入的取舍。
5. **权限与安全沙箱**：让 Agent 能执行命令但不至于删库跑路。
6. **可观测性**：日志、token 计量、可复现的会话记录。

这些能力可迁移到任何 Agent 类产品（客服、数据分析、运维助手等），Coding 只是一个"工具丰富、反馈明确"的绝佳练手场景。

---

## 1. 整体架构总览

### 1.1 分层视图

```
┌──────────────────────────────────────────────────────────┐
│                    交互层 (CLI / REPL / TUI)              │
│         用户输入、流式输出渲染、斜杠命令、审批提示         │
└───────────────────────────┬──────────────────────────────┘
                            │
┌───────────────────────────▼──────────────────────────────┐
│                     Agent 核心 (Agent Loop)               │
│   会话状态机 · 消息历史 · 工具调度 · 停止条件 · 压缩策略  │
└───────┬───────────────────┬───────────────────┬──────────┘
        │                   │                   │
┌───────▼──────┐   ┌────────▼────────┐  ┌───────▼─────────┐
│  模型抽象层  │   │    工具系统     │  │   上下文管理    │
│  LLMProvider │   │  Tool Registry  │  │ ContextManager  │
│ (可切换后端) │   │  + 各类 Tool    │  │  历史/压缩/注入 │
└───────┬──────┘   └────────┬────────┘  └─────────────────┘
        │                   │
┌───────▼──────┐   ┌────────▼────────────────────────────┐
│ Claude/OpenAI│   │ 权限网关 · 沙箱执行 · 文件系统访问   │
│ /本地 适配器 │   │ (bash / edit / read / search ...)   │
└──────────────┘   └─────────────────────────────────────┘
```

### 1.2 核心数据流（一次任务的生命周期）

1. 用户输入 prompt → 交互层封装为 `user` 消息，追加到消息历史。
2. Agent Loop 组装 system prompt + 工具定义 + 历史，调用**模型抽象层**。
3. 模型返回：要么是纯文本（回答完毕），要么包含**工具调用请求**（tool_use）。
4. 若有工具调用 → **权限网关**校验 → **工具系统**执行 → 得到结果（stdout、文件内容、diff 等）。
5. 结果作为 `tool_result` 消息回喂历史 → 回到第 2 步，进入下一轮。
6. 当模型返回不含工具调用的最终文本，或触发停止条件（回合上限、用户中断），循环结束。

**这个 2→3→4→5 的循环，就是整个项目 80% 的价值所在。** 其余都是围绕它的工程化。

---

## 2. Agent Loop：智能体主循环

### 2.1 概念模型

Agent Loop 本质是一个状态机，每一轮（turn）做一件事：把当前上下文交给模型，拿到决策，执行决策，更新上下文。伪代码：

```
messages = [system, user_task]
while True:
    response = llm.chat(messages, tools=tool_schemas)
    messages.append(response.assistant_message)

    if response has no tool_calls:
        break                     # 模型认为任务完成

    for call in response.tool_calls:
        if needs_approval(call):
            wait_for_user_approval(call)
        result = registry.execute(call)
        messages.append(tool_result(call.id, result))

    if turn_count > MAX_TURNS:     # 安全阀
        break
```

### 2.2 关键设计决策

**停止条件**要多重保险，避免死循环烧钱：
- 模型主动结束（无 tool_use）。
- 回合数上限（如 50 turns）。
- 累计 token / 花费上限。
- 用户 Ctrl-C 中断（要能优雅保存会话）。

**并行 vs 串行工具调用**：Claude 等模型一次可返回多个 tool_use。初期建议**串行执行**，实现简单、结果可预测；进阶再做只读工具（read/search）的并行化。

**流式（streaming）**：为体验必须支持流式输出。但工具调用参数要等完整 JSON 到齐才能执行，所以流式主要用于渲染文本增量和"正在调用工具 X"的提示。

**错误即上下文**：工具执行失败（命令报错、文件不存在）**不要抛异常中断循环**，而是把错误信息作为 `tool_result` 回喂给模型——模型往往能自己读懂报错并修正。这是 Coding Agent 能"自我纠错"的关键。

### 2.3 会话状态

一个 `Session` 至少要持有：

| 字段 | 说明 |
|------|------|
| `messages` | 完整消息历史（含 tool_use / tool_result） |
| `working_dir` | 工作目录（所有文件操作的根） |
| `config` | 模型、上限、权限模式等 |
| `usage` | 累计 token、花费统计 |
| `turn_count` | 当前回合数 |

建议把 Session 序列化到磁盘（JSON/JSONL），支持 `--resume` 续接和事后复盘。

---

## 3. 工具系统（Tool System）

工具是 Agent 的"手脚"。设计目标：**新增一个工具应该只需写一个类，自动注册、自动生成 schema、自动被调度**。

### 3.1 统一的 Tool 抽象

```python
from abc import ABC, abstractmethod
from pydantic import BaseModel

class Tool(ABC):
    name: str
    description: str
    Params: type[BaseModel]        # 用 pydantic 定义入参

    @abstractmethod
    def run(self, params: BaseModel, ctx: "ToolContext") -> "ToolResult":
        ...

    def to_schema(self) -> dict:
        # 从 pydantic 模型自动生成 JSON Schema，供模型 function calling 使用
        return {
            "name": self.name,
            "description": self.description,
            "input_schema": self.Params.model_json_schema(),
        }
```

用 **pydantic** 定义参数有三重好处：自动生成给模型看的 JSON Schema、自动校验模型传来的参数、类型安全的 Python 对象。

### 3.2 最小工具集（MVP 必备）

Claude Code 的强大来自一组精心设计的工具。你的 MVP 应至少实现：

| 工具 | 作用 | 关键设计点 |
|------|------|-----------|
| `read_file` | 读文件内容 | 带行号返回；大文件分页（offset/limit） |
| `write_file` | 新建/覆盖文件 | 覆盖前要求文件已被读过（防止盲写） |
| `edit_file` | 精确字符串替换 | old_string 必须唯一匹配，否则报错让模型重试 |
| `list_dir` / `glob` | 列目录 / 找文件 | 尊重 .gitignore |
| `grep` | 内容检索 | 底层用 ripgrep，返回文件:行号:内容 |
| `bash` | 执行 shell 命令 | **权限 + 超时 + 输出截断**，最危险也最强大 |

进阶工具：`apply_patch`（多文件 diff）、`web_fetch`、`todo_write`（让 Agent 自己管理任务清单）、`spawn_subagent`（子智能体）。

### 3.3 工具注册表（Registry）

```python
class ToolRegistry:
    def __init__(self):
        self._tools: dict[str, Tool] = {}

    def register(self, tool: Tool):
        self._tools[tool.name] = tool

    def schemas(self) -> list[dict]:
        return [t.to_schema() for t in self._tools.values()]

    def execute(self, name: str, raw_args: dict, ctx) -> "ToolResult":
        tool = self._tools[name]
        params = tool.Params(**raw_args)     # pydantic 校验
        return tool.run(params, ctx)
```

### 3.4 工具设计的经验法则

- **描述即接口**：`description` 就是给模型的"文档"。写清楚何时用、参数含义、返回格式，直接决定模型用得好不好。这是 prompt engineering 的核心战场。
- **让错误可读**：返回"文件不存在: foo.py，当前目录下相似文件有 bar.py"，比裸抛 `FileNotFoundError` 有用得多。
- **输出要截断**：`bash` 输出可能几万行，必须限制（如前 100 行 + 后 100 行 + 省略提示），否则爆上下文。
- **编辑用"精确替换"而非"给行号改"**：模型算行号容易错，用唯一字符串匹配替换更鲁棒（这正是 Claude Code edit 工具的做法）。

---

## 4. 多模型抽象层（可切换后端）

这是你明确要的能力。核心：**定义一个统一接口，为每个后端写一个适配器，屏蔽三件事的差异——请求格式、工具调用格式、流式事件格式。**

### 4.1 统一接口

```python
from dataclasses import dataclass

@dataclass
class ToolCall:
    id: str
    name: str
    arguments: dict

@dataclass
class LLMResponse:
    text: str
    tool_calls: list[ToolCall]
    stop_reason: str            # "end_turn" | "tool_use" | "max_tokens"
    usage: dict                 # input/output tokens

class LLMProvider(ABC):
    @abstractmethod
    def chat(self, messages: list[dict], tools: list[dict],
             stream: bool = True) -> LLMResponse:
        ...
```

### 4.2 各后端的差异点（重点）

| 维度 | Claude (Anthropic) | OpenAI 兼容 |
|------|-------------------|-------------|
| 工具字段 | `tools` + `tool_use` block | `tools` + `tool_calls` |
| 消息角色 | system 独立参数 | system 作为一条 message |
| 工具结果 | `tool_result` content block | `role: "tool"` message |
| 多模态/思考 | thinking blocks | reasoning (o 系列) |
| 流式事件 | SSE content_block_delta | SSE choices delta |

**设计要点**：内部维护一套"中立"的消息格式（你自己的 dataclass），在每个 Provider 的 `chat()` 里做**入向翻译（中立→后端）**和**出向翻译（后端→中立）**。Agent Loop 只跟中立格式打交道，完全不知道背后是谁。

### 4.3 推荐落地方式

- **Claude 后端**：用官方 `anthropic` SDK。工具调用能力强，与 Claude Code 血脉相承，建议作为首选调试后端。
- **OpenAI / 兼容后端**：用 `openai` SDK，`base_url` 可指向 OpenAI、本地 vLLM/Ollama、或各类兼容网关，一套适配器覆盖多家。
- **配置切换**：一个 `config.yaml` 决定 `provider: claude | openai`，工厂函数返回对应实例。

```python
def build_provider(cfg) -> LLMProvider:
    if cfg.provider == "claude":
        return ClaudeProvider(model=cfg.model, api_key=cfg.api_key)
    elif cfg.provider == "openai":
        return OpenAIProvider(model=cfg.model, base_url=cfg.base_url,
                              api_key=cfg.api_key)
    raise ValueError(cfg.provider)
```

> 提示：不同模型的**工具调用可靠性差异很大**。同一套 prompt，强模型能连续正确调用十几轮，弱模型可能三轮就乱套。抽象层让你能公平地横向评测各模型——这本身就是很好的学习。

---

## 5. 上下文管理（Context Engineering）

上下文窗口是有限且昂贵的资源。管理它的好坏，直接决定 Agent 能处理多大的任务。

### 5.1 三类要放进上下文的东西

1. **System Prompt**：角色设定、工具使用规范、代码风格约束、安全红线。
2. **项目上下文**：类似 Claude Code 的 `CLAUDE.md`——项目结构、约定、常用命令，随会话常驻。
3. **动态历史**：对话 + 工具调用与结果，会不断增长。

### 5.2 增长与压缩

历史会线性膨胀，尤其 `tool_result`（文件内容、命令输出）体积巨大。策略：

- **实时截断**：工具结果入历史前就截断超长输出。
- **触发式压缩（compaction）**：当 token 接近窗口阈值（如 70%），调用模型把早期历史**总结**成一段摘要，替换掉原始消息，保留最近 N 轮原文。
- **文件重读优于长期缓存**：不要把文件全文长期留在历史里，需要时让模型重新 `read_file`——上下文更干净。
- **按需注入**：只在相关时把文件/检索结果塞进去，而非一股脑全给。

### 5.3 一个实用的压缩触发逻辑

```python
def maybe_compact(session, provider):
    if session.usage_tokens > 0.7 * MODEL_CONTEXT_LIMIT:
        old = session.messages[:-KEEP_RECENT]
        summary = provider.chat(
            [{"role": "user",
              "content": f"用要点总结以下开发过程，保留关键决策/文件/待办：\n{old}"}],
            tools=[]).text
        session.messages = (
            [{"role": "user", "content": f"[早期进展摘要]\n{summary}"}]
            + session.messages[-KEEP_RECENT:]
        )
```

---

## 6. 权限与安全（不可跳过）

一个能执行 `bash` 和写文件的 Agent，如果没有约束，等于把 shell 交给一个偶尔会犯错的实习生。**这一层是区分"玩具"和"能用"的分水岭。**

### 6.1 权限模型（借鉴 Claude Code）

三档模式：

- **建议模式（默认）**：每个"有副作用"的工具调用（write/edit/bash）执行前，暂停并向用户展示"将要做什么"，等待批准（y / n / 总是允许该类）。
- **自动接受模式**：只读工具自动放行，写操作在白名单内自动放行。
- **完全自动（危险）**：全部放行，仅用于沙箱环境。

### 6.2 具体防护手段

- **只读 vs 写入分类**：每个工具声明 `side_effect: bool`，据此决定是否需审批。
- **路径隔离**：所有文件操作限制在 `working_dir` 内，拒绝 `../` 逃逸和绝对路径越界。
- **命令超时**：`bash` 强制超时（如 120s），防止挂死。
- **危险命令识别**：对 `rm -rf`、`git push --force`、`curl | sh` 等做正则拦截或强制二次确认。
- **沙箱执行（进阶）**：把 `bash` 放进 Docker 容器或受限子进程执行，与宿主机隔离。

### 6.3 审批交互示意

```
Agent 想要执行：
  bash: rm build/*.o
  理由：清理旧的编译产物
  [y] 允许  [n] 拒绝  [a] 总是允许 bash 清理类命令  [e] 编辑命令
>
```

---

## 7. 交互层（CLI / REPL）

初期做一个 **REPL 式命令行**即可，别急着上 Web/TUI。要素：

- **流式渲染**：模型文本增量输出；工具调用显示为可折叠的"⚙ 正在 read_file(foo.py)"。
- **斜杠命令**：`/clear`（清历史）、`/model`（切模型）、`/compact`（手动压缩）、`/resume`（续接会话）、`/cost`（看花费）。
- **审批提示**：如 6.3。
- **优雅中断**：Ctrl-C 停止当前生成但保留会话。

技术选型：`rich`（漂亮的终端渲染、markdown、语法高亮）+ `prompt_toolkit`（交互输入）。进阶可上 `textual` 做 TUI。

---

## 8. 目录结构建议

```
coding-agent/
├── pyproject.toml
├── config.yaml                # provider / model / 上限 / 权限模式
├── agent/
│   ├── loop.py                # Agent Loop 核心
│   ├── session.py             # 会话状态与持久化
│   ├── context.py             # 上下文管理与压缩
│   └── prompts.py             # system prompt 模板
├── providers/
│   ├── base.py                # LLMProvider 抽象 + 中立数据类
│   ├── claude.py              # Anthropic 适配器
│   ├── openai_compat.py       # OpenAI 兼容适配器
│   └── factory.py             # build_provider()
├── tools/
│   ├── base.py                # Tool 抽象 + Registry
│   ├── fs.py                  # read / write / edit / list
│   ├── search.py              # glob / grep
│   ├── shell.py               # bash（含超时、截断）
│   └── todo.py                # 任务清单工具
├── security/
│   ├── permissions.py         # 审批策略
│   └── sandbox.py             # 路径隔离 / 危险命令拦截
├── cli/
│   └── repl.py                # 命令行入口、渲染、斜杠命令
└── tests/
    └── ...                    # 工具与循环的单测
```

---

## 9. 分阶段实施路线图

建议**小步快跑、每阶段可运行**。不要一次性设计完美架构，边做边重构。

### 阶段一：能跑通闭环（1 周）
目标：一个只有 `read_file` + `bash` 两个工具、写死用 Claude 后端的最小 Agent，能完成"读一下 main.py 并告诉我它做什么"。
- 实现 Agent Loop 骨架（串行、非流式）。
- 硬编码一个 Provider，跑通 tool_use → 执行 → tool_result 回喂。
- **里程碑**：模型能自己决定调用 read_file 并给出解释。这一刻你就懂了 Agent 的本质。

### 阶段二：完善工具集与编辑能力（1–2 周）
- 加 `write_file` / `edit_file`（精确替换）/ `glob` / `grep`。
- 让 Agent 能真正**修改代码**并让改动生效。
- 加输出截断、错误回喂。
- **里程碑**：给它一个小 bug，它能定位、修改、验证。

### 阶段三：多模型抽象层（1 周）
- 抽出 `LLMProvider` 接口和中立消息格式。
- 实现 Claude 与 OpenAI 兼容两个适配器，配置切换。
- **里程碑**：改一行 config，同一任务换不同模型跑通。

### 阶段四：上下文管理 + 权限安全（1–2 周）
- 实现历史压缩、路径隔离、审批流程、危险命令拦截。
- **里程碑**：能处理跨多文件、长时间的任务而不爆窗口；bash 有审批。

### 阶段五：体验与可观测性（持续）
- 流式渲染、斜杠命令、会话持久化与 resume、token/花费统计、日志。
- 进阶：子智能体（subagent）、`CLAUDE.md` 式项目记忆、并行只读工具、MCP 工具接入。

---

## 10. 技术选型清单

| 用途 | 推荐 | 理由 |
|------|------|------|
| 语言 | Python 3.11+ | 生态、类型提示成熟 |
| 参数/Schema | pydantic v2 | 自动 JSON Schema + 校验 |
| Claude SDK | `anthropic` | 官方、工具调用一等公民 |
| OpenAI/兼容 | `openai` | base_url 可指向多家后端 |
| 终端渲染 | `rich` | markdown、语法高亮、面板 |
| 交互输入 | `prompt_toolkit` | 历史、补全、多行 |
| 代码检索 | `ripgrep`(子进程) | 快、尊重 gitignore |
| 配置 | `pydantic-settings` / yaml | 类型安全配置 |
| 测试 | `pytest` | 工具与循环单测 |
| 沙箱(进阶) | Docker / `subprocess` 限制 | bash 隔离 |

---

## 11. 常见坑与调试建议

- **模型不调用工具，只输出"我将会读取文件"**：description 写得不够明确，或没把 tools 正确传进请求。先打印实际请求体。
- **工具参数校验失败**：模型偶尔传错类型/漏字段。用 pydantic 报错回喂让它重试，别直接崩。
- **无限循环**：模型反复调同一个工具。加回合上限 + 检测"连续相同调用"预警。
- **上下文爆炸**：多半是 tool_result 没截断。优先查 bash / read_file 的输出体积。
- **换模型后表现骤降**：正常。工具调用可靠性是模型能力的直接体现，用它来对比模型。
- **调试利器**：把每一轮完整的 messages（含 schema）落盘成 JSONL，出问题时回放，比打断点高效得多。

---

## 12. 延伸方向（做完 MVP 之后）

- **子智能体（Subagents）**：主 Agent 派生子 Agent 处理独立子任务，各自独立上下文，结果汇总——Claude Code 的 Task 工具就是这个思路。
- **MCP（Model Context Protocol）接入**：把工具做成标准化的 MCP server，让你的 Agent 能复用生态里现成的工具。
- **计划模式（Plan Mode）**：先只读探索、产出方案让用户确认，再执行——降低"乱改一通"的风险。
- **评测集（Evals）**：攒一批"修 bug / 加功能"任务，自动化跑分，量化每次架构改动和换模型的影响。
- **记忆系统**：跨会话的项目知识沉淀（类似 CLAUDE.md + 长期记忆）。

---
