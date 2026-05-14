"""
MCP 服务端 —— 基于 fastmcp.FastMCP 构建教学示例

演示 MCP 协议的三个核心抽象：
1. Tool  —— 可被 LLM 调用的函数（类似 POST）
2. Resource —— 只读数据暴露（类似 GET）
3. Prompt —— 可复用的 prompt 模板

运行方式：
    python src/mcp/mcp_server.py              # stdio 模式（Claude Desktop 默认）
    fastmcp run src/mcp/mcp_server.py         # fastmcp CLI 启动
    fastmcp dev src/mcp/mcp_server.py         # 开发模式（热重载）
"""

from datetime import datetime
from fastmcp import FastMCP

# 创建 MCP Server 实例
mcp = FastMCP("HelloAgent MCP Server")


# ==================== 工具（Tools） ====================

@mcp.tool
def add(a: int, b: int) -> int:
    """执行两个整数的加法运算"""
    return a + b


@mcp.tool
def get_current_time() -> str:
    """返回当前系统日期和时间"""
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


@mcp.tool
def text_stats(text: str) -> dict:
    """
    统计文本信息，返回字符数、单词数和行数。

    Args:
        text: 需要统计的文本内容
    """
    return {
        "char_count": len(text),
        "word_count": len(text.split()),
        "line_count": len(text.splitlines()) if text else 0,
    }


# ==================== 资源（Resources） ====================

@mcp.resource("info://project")
def get_project_info() -> str:
    """返回项目基本信息 —— 演示 MCP Resource 的只读数据暴露"""
    return """
HelloAgent —— 学习 AI Agent 编程的教学项目

项目从零开始构建多种 Agent 架构：
- Simple QA Agent: 基础问答
- ReAct Agent: 思考-行动-观察循环
- Plan-Execute Agent: 计划-执行-修订
- Reflection Agent: 生成-评审-修订
- MCP Server/Client: Model Context Protocol

技术栈: Python 3.10+, OpenAI SDK, DeepSeek API
许可证: MIT
""".strip()


# ==================== 提示模板（Prompts） ====================

@mcp.prompt
def explain_code(code: str, language: str = "python") -> str:
    """
    生成一个引导 LLM 解释代码的 prompt 模板。

    Args:
        code: 需要解释的代码片段
        language: 编程语言（默认 python）
    """
    return f"""请详细解释以下 {language} 代码的功能和执行逻辑：

```{language}
{code}
```

要求：
1. 逐段分析代码结构
2. 说明关键函数/类的作用
3. 指出值得注意的设计模式或技巧
4. 用中文回答"""


# ==================== 入口 ====================

if __name__ == "__main__":
    # stdio transport 是 MCP 的默认传输方式
    # Claude Desktop 等 MCP Host 通过 stdin/stdout 与本进程通信
    mcp.run()
