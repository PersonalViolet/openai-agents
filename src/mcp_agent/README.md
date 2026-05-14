# MCP（Model Context Protocol）教学包

## 什么是 MCP？

MCP（Model Context Protocol）是一种开放协议，标准化了应用向 LLM 提供上下文的方式。你可以把它想象成 AI 应用的 "USB-C 接口"——就像 USB-C 让各种设备都能即插即用一样，MCP 让各种工具和数据源都能被 LLM 标准化地连接和调用。

### 为什么需要 MCP？

回顾 helloAgent 项目之前的实现，所有 Agent 的工具都是**硬编码**在 ToolRegistry 中的：

```python
# 旧方式：工具与 Agent 紧密耦合
@registry.register(name="calculator", ...)
def calculator(expression: str) -> str:
    return str(eval(expression))
```

这种方式的问题：
- 工具写死在 Agent 代码里，换个 Agent 就要重写
- 不同语言/框架的工具无法互通（Python 写的 Agent 用不了 Node.js 生态的工具）
- 每次新增工具都要修改 Agent 代码、重新部署

**MCP 的解决方案**：将工具提供方（Server）和消费方（Client/Agent）**解耦**：

```
┌──────────────┐     MCP 协议      ┌──────────────────┐
│  LLM Agent   │ ◄──────────────► │  MCP Server A     │
│  (MCP Client)│                   │  (工具: 计算器)   │
│              │                   └──────────────────┘
│              │     MCP 协议      ┌──────────────────┐
│              │ ◄──────────────► │  MCP Server B     │
└──────────────┘                   │  (工具: GitHub)   │
                                   └──────────────────┘
```

### MCP 核心抽象

| 抽象 | 类比 HTTP | 用途 |
|------|-----------|------|
| **Tool** | POST | 可被 LLM 调用的函数，执行操作或获取数据 |
| **Resource** | GET | 只读数据暴露，如配置文件、文档内容 |
| **Prompt** | - | 可复用的 prompt 模板，引导 LLM 行为 |

---

## 包结构

```
src/mcp_agent/
    __init__.py            # 导出 MCPClient, helloagent_mcp_server, create_github_client
    mcp_server.py          # 任务 B：本地 MCP Server 示例（基于 fastmcp）
    mcp_client.py          # 任务 A：MCP Client 封装（同步接口，封装 fastmcp.Client）
    github_mcp_demo.py     # 任务 A：使用 GitHub MCP Server 的完整示例
    README.md              # 本文档
```

> 包名用 `mcp_agent` 而非 `mcp`，是为了避免与 fastmcp 依赖的官方 `mcp` SDK 包发生命名冲突。

---

## 任务 B：本地 MCP Server（mcp_server.py）

基于 `fastmcp.FastMCP` 构建，用**装饰器**即可将普通 Python 函数变为 MCP 工具、资源、Prompt 模板。

### 三个核心组件

#### 1. Tool —— 可调用的函数

```python
from fastmcp import FastMCP

mcp = FastMCP("HelloAgent MCP Server")

@mcp.tool
def add(a: int, b: int) -> int:
    """执行两个整数的加法运算"""
    return a + b

@mcp.tool
def text_stats(text: str) -> dict:
    """统计文本信息"""
    return {
        "char_count": len(text),
        "word_count": len(text.split()),
        "line_count": len(text.splitlines()) if text else 0,
    }
```

**关键点**：FastMCP 自动从函数签名（type hints）和 docstring 生成 JSON Schema，无需手动编写。

#### 2. Resource —— 只读数据暴露

```python
@mcp.resource("info://project")
def get_project_info() -> str:
    """返回项目基本信息"""
    return "HelloAgent —— 学习 AI Agent 编程的教学项目"
```

资源通过 URI 访问（如 `info://project`），LLM 可以请求读取这些数据。

#### 3. Prompt —— 可复用的模板

```python
@mcp.prompt
def explain_code(code: str, language: str = "python") -> str:
    """生成引导 LLM 解释代码的 prompt"""
    return f"""请详细解释以下 {language} 代码：
```{language}
{code}
```
要求用中文回答。"""
```

Prompt 模板可以在 Client 端渲染后直接发给 LLM，实现 prompt 复用。

### 运行 Server

```bash
# stdio 模式（Claude Desktop / MCP Host 的默认方式）
python src/mcp_agent/mcp_server.py

# fastmcp CLI 启动（HTTP 模式）
fastmcp run src/mcp_agent/mcp_server.py --transport http

# 开发模式（热重载）
fastmcp dev src/mcp_agent/mcp_server.py
```

---

## 任务 A：MCP Client（mcp_client.py）

### MCPClient 类

封装了 `fastmcp.Client`，提供**同步方法**接口，与项目其他 Agent 的 `run()` 风格一致。

### 三种传输模式

| Transport | 适用场景 | 构造示例 |
|-----------|----------|----------|
| **stdio** | 本地 MCP Server（子进程通信） | `MCPClient("python server.py")` |
| **HTTP** | 远程 MCP Server | `MCPClient("http://localhost:8000/mcp")` |
| **in-memory** | 测试（无需启动子进程） | `MCPClient(fastmcp_instance)` |

### 核心 API

```python
from mcp_agent import MCPClient

# 上下文管理器（推荐）
with MCPClient("python src/mcp_agent/mcp_server.py") as client:
    # 列出 Server 提供的工具
    tools = client.list_tools()

    # 调用工具
    result = client.call_tool("add", {"a": 3, "b": 5})

    # 读取资源
    info = client.read_resource("info://project")

    # 获取渲染后的 prompt 模板
    prompt = client.get_prompt("explain_code", {"code": "print(1+1)", "language": "python"})
```

### 关键技术点

**事件循环管理**：`fastmcp.Client` 是异步上下文管理器（`async with`），需要在同一个事件循环中完成连接→使用→断开。`MCPClient` 内部使用后台线程 + `run_coroutine_threadsafe` 维护持久事件循环，保证 `__aenter__` 启动的后台任务在整个 `with` 块生命周期内都不会被意外取消。

**结果解析**：`call_tool` 返回的 `CallToolResult` 包含 `content` 列表，每个元素可能是 `TextContent`、`EmbeddedResource` 等类型。MCPClient 统一提取文本内容并拼接为字符串返回。

---

## 任务 A：GitHub MCP 示例（github_mcp_demo.py）

### 工作原理

GitHub MCP Server（`@modelcontextprotocol/server-github`）是一个 Node.js 实现的 MCP Server，由 GitHub 官方维护。它通过 npx 启动，将 GitHub REST API 封装为 MCP Tools。

```
┌──────────────┐   stdio    ┌──────────────────┐   HTTPS    ┌──────────────┐
│  MCPClient   │◄──────────►│  GitHub MCP      │◄─────────►│  GitHub API  │
│  (Python)    │            │  Server (Node.js) │           │  (api.github)│
└──────────────┘            └──────────────────┘           └──────────────┘
```

### 前置条件

1. **Node.js** 已安装（npx 需要）
2. **GitHub Personal Access Token**
   - 访问 [GitHub Settings > Personal access tokens](https://github.com/settings/tokens)
   - 创建 token，勾选权限：`repo`、`read:org`、`read:user`
3. **环境变量设置**：在 `.env` 文件中添加：
   ```
   GITHUB_PERSONAL_ACCESS_TOKEN=ghp_xxxxxxxxxxxx
   ```

### 运行 Demo

```bash
python src/mcp_agent/github_mcp_demo.py
```

### create_github_client 工厂函数

```python
from mcp_agent import create_github_client

client = create_github_client()  # 自动从环境变量读取 token
# 或显式传入
client = create_github_client(token="ghp_xxx")

with client:
    # 列出 GitHub MCP Server 提供的所有工具（几十个！）
    tools = client.list_tools()

    # 搜索仓库
    result = client.call_tool("search_repositories", {
        "query": "mcp server",
        "per_page": 5,
    })

    # 查看 Issue
    result = client.call_tool("get_issue", {
        "owner": "PrefectHQ",
        "repo": "fastmcp",
        "issue_number": 1,
    })

    # 读取文件内容
    result = client.call_tool("get_file_contents", {
        "owner": "anthropics",
        "repo": "claude-code",
        "path": "README.md",
    })
```

### GitHub MCP Server 提供的部分工具

| 工具名 | 功能 |
|--------|------|
| `search_repositories` | 搜索仓库 |
| `search_code` | 搜索代码 |
| `search_issues` | 搜索 Issues |
| `get_issue` | 获取 Issue 详情 |
| `create_issue` | 创建 Issue |
| `list_commits` | 查看提交历史 |
| `get_file_contents` | 读取文件内容 |
| `create_pull_request` | 创建 PR |
| `list_branches` | 列出分支 |
| ... | 共数十个工具 |

---

## 运行命令参考

```bash
# 安装依赖
pip install -e ".[dev]"

# 运行 MCP 单元测试
python -m pytest tests/test_mcp.py -m "not integration" -v

# 运行 MCP 集成测试（需要 GitHub token）
python -m pytest tests/test_mcp.py -m "integration" -v

# 运行服务端（stdio 模式，会阻塞等待标准输入）
python src/mcp_agent/mcp_server.py

# 运行客户端 Demo（连接本地 Server）
python src/mcp_agent/mcp_client.py

# 运行 GitHub MCP Demo
python src/mcp_agent/github_mcp_demo.py
```

---

## 与项目其他 Agent 的关系

MCP 为 helloAgent 项目打开了一扇新的大门：此前所有工具都需要在 Python 代码中手动注册，现在可以**动态发现和调用任何 MCP 兼容的工具服务**。

### 将 MCP 工具接入 ReactAgent

```python
from react_agent import ReactAgent, registry
from mcp_agent import MCPClient

# 从 MCP Server 加载工具到 ReactAgent 的 ToolRegistry
with MCPClient("python src/mcp_agent/mcp_server.py") as mcp:
    for tool_info in mcp.list_tools():
        name = tool_info["name"]
        desc = tool_info["description"]
        params = tool_info["parameters"]

        # 动态注册到 ReactAgent 的工具注册中心
        @registry.register(name=name, description=desc, parameters=params)
        def mcp_tool(**kwargs):
            return mcp.call_tool(name, kwargs)

    # ReactAgent 现在可以使用 MCP Server 提供的所有工具了！
    agent = ReactAgent()
    answer = agent.run("帮我统计这段话的字数：Hello World from MCP!")
```

这意味着：
- 用 Python 的 ReactAgent 可以调用 Node.js、Go、Rust 等各种语言实现的 MCP Server
- 新增工具只需启动对应的 MCP Server，无需修改 Agent 代码
- 工具可以独立升级、部署和安全审计

### 学习路径建议

1. 先理解 `mcp_server.py`，理解 Tool/Resource/Prompt 三个抽象
2. 运行 `mcp_client.py`，观察 client ↔ server 的交互过程
3. 配置 GitHub Token，运行 `github_mcp_demo.py`，感受 MCP 生态的强大
4. 尝试将 MCP 工具接入 ReactAgent 或 PlanExecuteAgent
