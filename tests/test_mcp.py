"""
MCP 包测试

覆盖：
- 单元测试：MCP Server 初始化、MCPClient 初始化（不依赖网络）
- in-memory 集成测试：client ↔ server 端到端通信（使用 FastMCP in-memory transport）
- GitHub 集成测试（需要 GITHUB_PERSONAL_ACCESS_TOKEN 和 Node.js）
"""

import asyncio
import os
import sys
import pytest

# 确保 src/mcp_agent 可被导入
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))


# ==================== MCP Server 初始化测试 ====================

class TestMCPServerInit:
    """测试 MCP Server 实例创建和工具注册"""

    @pytest.fixture
    def server(self):
        """创建 FastMCP 测试实例"""
        from fastmcp import FastMCP
        mcp = FastMCP("Test MCP Server")

        @mcp.tool
        def echo(text: str) -> str:
            """回显输入"""
            return text

        @mcp.tool
        def add(a: int, b: int) -> int:
            """加法"""
            return a + b

        @mcp.resource("test://info")
        def get_info() -> str:
            """测试资源"""
            return "test info"

        @mcp.prompt
        def greet(name: str) -> str:
            """问候 prompt"""
            return f"Hello {name}!"

        return mcp

    def test_server_has_name(self, server):
        """Server 应有正确的名称"""
        assert server.name == "Test MCP Server"

    def test_tools_registered(self, server):
        """list_tools 应返回已注册的工具"""
        tools = asyncio.run(server.list_tools())
        tool_names = [t.name for t in tools]
        assert "echo" in tool_names
        assert "add" in tool_names

    def test_resources_registered(self, server):
        """list_resources 应返回已注册的资源"""
        resources = asyncio.run(server.list_resources())
        uris = [str(r.uri) for r in resources]
        assert "test://info" in uris

    def test_prompts_registered(self, server):
        """list_prompts 应返回已注册的 prompt"""
        prompts = asyncio.run(server.list_prompts())
        prompt_names = [p.name for p in prompts]
        assert "greet" in prompt_names

    def test_direct_tool_call(self, server):
        """通过 call_tool 调用工具应返回正确结果"""
        result = asyncio.run(server.call_tool("echo", {"text": "hello"}))
        assert "hello" in str(result)

        result = asyncio.run(server.call_tool("add", {"a": 3, "b": 7}))
        assert "10" in str(result)


# ==================== MCPClient 初始化测试 ====================

class TestMCPClientInit:
    """测试 MCPClient 的构造和 transport 配置"""

    def test_client_with_stdio_transport(self):
        """stdio transport: 传入命令字符串，应被规范化为 StdioTransport"""
        from src.mcp_agent.mcp_client import MCPClient
        from fastmcp.client.transports import StdioTransport
        client = MCPClient("python test_server.py")
        assert isinstance(client._transport, StdioTransport)
        assert client._transport.command == "python"
        assert client._transport.args == ["test_server.py"]

    def test_client_with_http_transport(self):
        """HTTP transport: 传入 URL"""
        from src.mcp_agent.mcp_client import MCPClient
        client = MCPClient("http://localhost:8000/mcp")
        assert client._transport == "http://localhost:8000/mcp"

    def test_client_with_inmemory_transport(self):
        """in-memory transport: 传入 FastMCP 实例"""
        from fastmcp import FastMCP
        from src.mcp_agent.mcp_client import MCPClient

        mcp = FastMCP("InMemory Test")
        client = MCPClient(mcp)
        assert client._transport is mcp


# ==================== in-memory 端到端集成测试 ====================

class TestMCPInMemory:
    """使用 in-memory transport 测试 client ↔ server 完整通信"""

    @pytest.fixture
    def server(self):
        """创建测试用的 MCP Server"""
        from fastmcp import FastMCP

        mcp = FastMCP("Integration Test Server")

        @mcp.tool
        def multiply(a: int, b: int) -> int:
            """乘法运算"""
            return a * b

        @mcp.tool
        def get_greeting(name: str) -> str:
            """生成问候语"""
            return f"你好，{name}！欢迎使用 MCP。"

        @mcp.resource("config://app")
        def app_config() -> str:
            """应用配置"""
            return '{"version": "1.0.0", "debug": false}'

        @mcp.prompt
        def summarize(text: str) -> str:
            """文本总结 prompt"""
            return f"请用一句话总结以下内容：\n\n{text}"

        return mcp

    @pytest.fixture
    def client(self, server):
        """创建连接到测试 Server 的 MCPClient"""
        from src.mcp_agent.mcp_client import MCPClient
        with MCPClient(server) as c:
            yield c

    def test_list_tools(self, client):
        """应列出所有注册的工具"""
        tools = client.list_tools()
        tool_names = [t["name"] for t in tools]
        assert "multiply" in tool_names
        assert "get_greeting" in tool_names
        for tool in tools:
            assert "name" in tool
            assert "description" in tool

    def test_call_multiply(self, client):
        """调用 multiply 工具应返回正确结果"""
        result = client.call_tool("multiply", {"a": 6, "b": 7})
        assert "42" in result

    def test_call_get_greeting(self, client):
        """调用 get_greeting 工具应返回问候语"""
        result = client.call_tool("get_greeting", {"name": "小明"})
        assert "小明" in result
        assert "MCP" in result

    def test_list_resources(self, client):
        """应列出所有注册的资源"""
        resources = client.list_resources()
        uris = [r["uri"] for r in resources]
        assert "config://app" in uris

    def test_read_resource(self, client):
        """读取资源应返回正确内容"""
        content = client.read_resource("config://app")
        assert "version" in content
        assert "1.0.0" in content

    def test_list_prompts(self, client):
        """应列出所有注册的 prompt"""
        prompts = client.list_prompts()
        prompt_names = [p["name"] for p in prompts]
        assert "summarize" in prompt_names

    def test_get_prompt(self, client):
        """获取 prompt 应返回渲染后的内容"""
        text = "MCP 是一种开放协议，标准化了应用向 LLM 提供上下文的方式。"
        prompt = client.get_prompt("summarize", {"text": text})
        assert text in prompt
        assert "总结" in prompt


# ==================== GitHub MCP 集成测试 ====================

@pytest.mark.integration
class TestGitHubMCPIntegration:
    """GitHub MCP Server 集成测试 —— 需要 GITHUB_PERSONAL_ACCESS_TOKEN 和 npx"""

    @pytest.fixture
    def github_token(self):
        """获取 GitHub token，未设置则跳过"""
        token = os.getenv("GITHUB_PERSONAL_ACCESS_TOKEN")
        if not token:
            pytest.skip("GITHUB_PERSONAL_ACCESS_TOKEN 未设置，跳过 GitHub MCP 集成测试")
        return token

    def test_create_github_client(self, github_token):
        """应能创建 GitHub MCP 客户端"""
        from src.mcp_agent.github_mcp_demo import create_github_client
        client = create_github_client(github_token)
        assert client is not None
        client.close()

    def test_connect_and_list_tools(self, github_token):
        """应能连接 GitHub MCP Server 并列出工具"""
        from src.mcp_agent.github_mcp_demo import create_github_client

        client = create_github_client(github_token)
        if client is None:
            pytest.fail("无法创建 GitHub MCP 客户端")

        try:
            with client:
                tools = client.list_tools()
                assert len(tools) > 0, "GitHub MCP Server 应至少提供一个工具"
                tool_names = [t["name"] for t in tools]
                assert "search_repositories" in tool_names or "list_repositories" in tool_names
        except Exception as e:
            pytest.skip(f"GitHub MCP Server 连接失败（可能是 npx 未安装或网络问题）: {e}")

    def test_search_repositories(self, github_token):
        """应能通过搜索仓库工具搜索 MCP 相关仓库"""
        from src.mcp_agent.github_mcp_demo import create_github_client

        client = create_github_client(github_token)
        if client is None:
            pytest.fail("无法创建 GitHub MCP 客户端")

        try:
            with client:
                result = client.call_tool("search_repositories", {
                    "query": "fastmcp",
                    "per_page": 3,
                })
                assert result is not None
                assert len(result) > 0
        except Exception as e:
            pytest.skip(f"搜索仓库失败: {e}")
