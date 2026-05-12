# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## 项目概述

这是一个学习 AI Agent 编程的教学项目，从零开始构建三种 Agent 架构，逐步演进复杂度。所有 Agent 通过 DeepSeek API（兼容 OpenAI SDK）调用 LLM。

## 开发命令

```bash
# 安装依赖
pip install -e ".[dev]"

# 运行所有单元测试（跳过集成测试）
python -m pytest tests/ -m "not integration" -v

# 运行全部测试（包括需要 API 的集成测试）
python -m pytest tests/ -v

# 运行单个测试文件
python -m pytest tests/test_react_agent.py -v

# 运行特定测试类
python -m pytest tests/test_react_agent.py::TestNewReactAgentIntegration -v -s

# 收集测试列表（不执行）
python -m pytest tests/ --collect-only -q
```

## 架构：三层 Agent 演进

代码按复杂度递增分为三个独立包，每层都是独立的实现，不相互继承：

### 1. `src/simple_qa_agent/` — 基础问答 Agent

最简封装：OpenAI 客户端 + 对话历史管理。`chat()` 方法将用户问题发给 LLM 并返回文本回答。对话历史限制最近 10 条消息以防止 token 溢出。

### 2. `src/simple_react_agent/` — 旧版 ReAct（正则解析）

手动实现完整的 ReAct 循环。`react_engine.py` 维护一个不断增长的 prompt 字符串，用正则表达式从 LLM 的文本输出中抓取 `Action:` 和 `Action Input:`，调用本地 Python 函数，再将结果以 `Observation:` 形式拼回 prompt。`LLMClient` 设置 `stop=["Observation:"]` 防止模型自行生成虚假的工具结果。

关键局限：依赖文本格式解析，模型若不严格遵循输出格式则提取失败。

**注意**：该包内使用隐式相对导入（`from llm_client import LLMClient`），仅当从包内运行或通过 `-m` 指定模块时才能正确解析。

### 3. `src/react_agent/` — 新版 ReAct（function calling）

使用 OpenAI 原生的 `tools` 参数和 function calling 机制。核心流程：

- `ToolRegistry` 为每个工具生成 JSON Schema 定义，`get_tools_definitions()` 返回可直接传入 `chat.completions.create(tools=...)` 的列表
- `ReactAgent.run()` 维护标准 `messages` 列表（system/user/assistant/tool 角色），每轮检查 `message.tool_calls`：有则执行并追加 `role: "tool"` 消息，无则返回最终回答
- 支持单轮多工具并行调用
- `_safe_print()` 处理 Windows 终端 GBK 编码对 emoji 的兼容问题

### 工具注册

两种 `ToolRegistry` 都使用装饰器模式注册工具。工具定义在各自 `tool_registry.py` 的模块级别，通过模块级全局单例 `registry` 访问。内置三个工具：`calculator`（使用 `eval()`，仅用于教学）、`get_length`、`get_time`。

### 测试结构

- `tests/test_basic_agent.py` — SimpleQAAgent 的单元测试和集成测试
- `tests/test_react_agent.py` — 新旧两版 ToolRegistry 和 Agent 的单元测试和集成测试
- 标记 `@pytest.mark.integration` 用于需要 `DEEPSEEK_API_KEY` 和网络的测试
- 单元测试使用 `monkeypatch` 模拟/清除环境变量，不实际调用 API

## 配置

- API 密钥通过 `.env` 文件中的 `DEEPSEEK_API_KEY` 设置，由 `python-dotenv` 加载
- Python >= 3.10（代码使用了 `str | None` 联合类型语法）
- 默认模型为 `deepseek-v4-flash`，可通过构造函数参数覆盖
- `.claude/settings.local.json` 已为常用测试命令配置了 allowlist 权限
