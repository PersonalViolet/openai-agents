"""
GitHub MCP 客户端示例 —— 连接 GitHub 官方 MCP Server

前置条件：
1. 安装 Node.js（npx 需要）
2. 创建 GitHub Personal Access Token（Settings > Developer settings > Personal access tokens）
   需要的权限: repo, read:org, read:user
3. 设置环境变量: GITHUB_PERSONAL_ACCESS_TOKEN=your_token_here

工作原理：
- 通过 npx 启动 @modelcontextprotocol/server-github（一个 Node.js MCP Server）
- MCP Client 通过 stdio 与 GitHub MCP Server 通信
- Client 自动发现 GitHub 提供的所有工具（搜索仓库、管理 issue、查看 PR 等）
- Client 无需知道每个工具的 API 细节，一切通过 MCP 协议完成

MCP 协议的价值：
- 工具提供方（GitHub MCP Server）和消费方（我们的 Client）完全解耦
- Server 可以随时升级、增加工具，Client 无需修改
- 任何 MCP Host（Claude Desktop、VS Code、自定义 Agent）都能即插即用
"""

import os
import sys
from dotenv import load_dotenv

load_dotenv()

# 将上级目录加入路径以支持直接运行本文件
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from mcp_agent.mcp_client import MCPClient


def create_github_client(token: str | None = None) -> MCPClient | None:
    """
    创建连接到 GitHub MCP Server 的 MCP 客户端。

    Args:
        token: GitHub Personal Access Token，不传则从环境变量读取

    Returns:
        MCPClient: 已连接的客户端实例，失败返回 None

    环境变量要求:
        GITHUB_PERSONAL_ACCESS_TOKEN: GitHub 个人访问令牌
    """
    token = token or os.getenv("GITHUB_PERSONAL_ACCESS_TOKEN")
    if not token:
        print("错误：未设置 GITHUB_PERSONAL_ACCESS_TOKEN 环境变量")
        print("获取方式: GitHub Settings > Developer settings > Personal access tokens")
        print("所需权限: repo, read:org, read:user")
        return None

    # 通过 npx 启动 GitHub MCP Server，设置环境变量传递 token
    import copy
    env = copy.copy(os.environ)
    env["GITHUB_PERSONAL_ACCESS_TOKEN"] = token

    # 注意：fastmcp.Client 支持通过 env 参数传递环境变量给子进程
    client = MCPClient({
        "command": "npx",
        "args": ["-y", "@modelcontextprotocol/server-github"],
        "env": {"GITHUB_PERSONAL_ACCESS_TOKEN": token},
    })
    return client


def _safe_print(*args, **kwargs):
    """处理 Windows 终端编码兼容性"""
    try:
        print(*args, **kwargs)
    except UnicodeEncodeError:
        safe_args = []
        for arg in args:
            if isinstance(arg, str):
                arg = arg.encode(sys.stdout.encoding or "gbk", errors="replace").decode(
                    sys.stdout.encoding or "gbk"
                )
            safe_args.append(arg)
        print(*safe_args, **kwargs)


# ==================== Demo ====================

if __name__ == "__main__":
    _safe_print("=" * 60)
    _safe_print("  GitHub MCP Client Demo")
    _safe_print("=" * 60)

    token = os.getenv("GITHUB_PERSONAL_ACCESS_TOKEN")
    if not token:
        _safe_print("\n请先设置 GITHUB_PERSONAL_ACCESS_TOKEN 环境变量")
        _safe_print("创建 token: https://github.com/settings/tokens")
        _safe_print("需要勾选权限: repo, read:org, read:user")
        _safe_print("\n在 .env 文件中添加:")
        _safe_print("  GITHUB_PERSONAL_ACCESS_TOKEN=ghp_xxxxxxxxxxxx")
        sys.exit(1)

    client = create_github_client(token)
    if client is None:
        sys.exit(1)

    _safe_print("\n已连接 GitHub MCP Server！")

    with client:
        # 1. 列出 GitHub MCP Server 提供的所有工具
        _safe_print("\n[1] GitHub MCP Server 提供的工具列表:")
        tools = client.list_tools()
        for tool in tools:
            _safe_print(f"    - {tool['name']}")
            desc = tool.get('description', '')
            if desc:
                # 只显示第一行描述，避免输出过长
                first_line = desc.split('\n')[0][:100]
                _safe_print(f"      {first_line}")
        _safe_print(f"\n  共 {len(tools)} 个工具")

        # 2. 演示搜索仓库（最常用的 GitHub MCP 工具之一）
        _safe_print("\n[2] 搜索仓库示例: search_repositories(query='mcp server', per_page=3)")
        try:
            result = client.call_tool("search_repositories", {
                "query": "mcp server",
                "per_page": 3,
            })
            _safe_print(f"    搜索结果:\n{result[:500]}...")
        except Exception as e:
            _safe_print(f"    调用失败: {e}")

        # 3. 演示获取 issue（需要提供具体的 owner/repo）
        _safe_print("\n[3] 工具使用说明:")
        _safe_print("    - search_repositories: 搜索 GitHub 仓库")
        _safe_print("    - search_issues: 搜索 Issues")
        _safe_print("    - search_code: 搜索代码")
        _safe_print("    - get_issue: 获取 Issue 详情")
        _safe_print("    - create_issue: 创建 Issue")
        _safe_print("    - list_commits: 查看提交历史")
        _safe_print("    - get_file_contents: 读取文件内容")
        _safe_print("    - create_pull_request: 创建 PR")
        _safe_print("    - And More...")

    _safe_print("\nDemo 完成！")
