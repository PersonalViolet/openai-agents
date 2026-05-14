"""
MCP 客户端 —— 封装 fastmcp.Client，连接并调用 MCP 服务

支持三种传输方式（transport）：
- stdio:    通过子进程 stdin/stdout 通信，适合本地 MCP Server
- http:     通过 HTTP 协议通信，适合远程 MCP Server
- in-memory:直接传入 FastMCP 实例，适合测试

MCP 协议让 Client 无需预先知道 Server 提供了哪些工具，
而是通过协议动态发现（list_tools）和调用（call_tool）。
"""

import asyncio
import os
import threading
from fastmcp import Client as FastMCPClient
from fastmcp import FastMCP


class MCPClient:
    """
    MCP 客户端封装。

    将 fastmcp.Client 的异步接口封装为同步方法，
    调用风格与项目其他 Agent（ReactAgent.run()）保持一致。

    使用示例：

        # stdio 模式连接本地 MCP Server
        client = MCPClient("python src/mcp_agent/mcp_server.py")
        tools = client.list_tools()
        result = client.call_tool("add", {"a": 3, "b": 5})
        client.close()

        # HTTP 模式连接远程 MCP Server
        client = MCPClient("http://localhost:8000/mcp")

        # in-memory 模式（测试用）
        from mcp_agent.mcp_server import mcp
        client = MCPClient(mcp)

        # 上下文管理器（推荐）
        with MCPClient("python src/mcp_agent/mcp_server.py") as client:
            print(client.call_tool("get_current_time", {}))
    """

    def __init__(self, transport: str | FastMCP | dict):
        """
        初始化 MCP 客户端。

        Args:
            transport: MCP Server 的连接方式
                - str (命令): stdio transport，如 "python server.py"
                - str (URL):  HTTP transport，如 "http://localhost:8000/mcp"
                - FastMCP:   in-memory transport，用于测试
                - dict:      带 command/args 的 stdio 配置，或多 server 配置
        """
        self._transport = self._normalize_transport(transport)
        self._client: FastMCPClient | None = None
        self._loop: asyncio.AbstractEventLoop | None = None
        self._thread: threading.Thread | None = None

    @staticmethod
    def _normalize_transport(transport):
        """将各种 transport 格式统一为 fastmcp 可识别的格式"""
        # FastMCP 实例直接传
        if isinstance(transport, FastMCP):
            return transport

        # URL 字符串直接传
        if isinstance(transport, str):
            if transport.startswith("http://") or transport.startswith("https://"):
                return transport
            # 命令字符串 → StdioTransport
            parts = transport.split()
            from fastmcp.client.transports import StdioTransport
            return StdioTransport(command=parts[0], args=parts[1:])

        # dict: 如果有 command 键，是 stdio 配置 → 包装为 mcpServers 格式
        if isinstance(transport, dict) and "command" in transport:
            return {"mcpServers": {"_": transport}}

        return transport

    def _get_client(self) -> FastMCPClient:
        """延迟创建 fastmcp.Client 实例"""
        if self._client is None:
            self._client = FastMCPClient(self._transport)
        return self._client

    # ---- 异步运行辅助 ----

    def _run_coro_threadsafe(self, coro):
        """在持久事件循环上运行协程（上下文管理器模式下使用）"""
        if self._loop is not None and self._loop.is_running():
            future = asyncio.run_coroutine_threadsafe(coro, self._loop)
            return future.result()
        else:
            # 回退：没有持久循环时直接 asyncio.run
            return asyncio.run(coro)

    # ---- 上下文管理器（保持事件循环存活） ----

    def __enter__(self):
        # 创建新事件循环，在后台线程中持续运行
        self._loop = asyncio.new_event_loop()
        self._thread = threading.Thread(target=self._loop.run_forever, daemon=True)
        self._thread.start()

        # 在持久循环上调度 __aenter__
        async def _enter():
            await self._get_client().__aenter__()

        self._run_coro_threadsafe(_enter())
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        if self._client is not None:
            async def _exit():
                await self._client.__aexit__(exc_type, exc_val, exc_tb)

            try:
                self._run_coro_threadsafe(_exit())
            finally:
                if self._loop is not None:
                    self._loop.call_soon_threadsafe(self._loop.stop)
                    self._thread.join(timeout=5)
                self._client = None
                self._loop = None
                self._thread = None
        return False

    def close(self):
        """关闭客户端连接（同时支持上下文管理器内外两种场景）"""
        if self._client is None:
            return

        async def _close():
            await self._client.__aexit__(None, None, None)

        if self._loop is not None and self._loop.is_running():
            # 上下文管理器模式
            try:
                self._run_coro_threadsafe(_close())
            finally:
                self._loop.call_soon_threadsafe(self._loop.stop)
                self._thread.join(timeout=5)
                self._loop = None
                self._thread = None
        else:
            # 非上下文管理器模式
            asyncio.run(_close())

        self._client = None

    # ---- 工具（Tools） ----

    def list_tools(self) -> list[dict]:
        """
        列出 MCP Server 提供的所有工具。

        Returns:
            list[dict]: 工具信息列表，每个包含 name、description、parameters 等字段
        """
        client = self._get_client()
        tools = self._run_coro_threadsafe(client.list_tools())

        result = []
        for tool in tools:
            result.append({
                "name": tool.name,
                "description": tool.description or "",
                "parameters": tool.inputSchema if hasattr(tool, "inputSchema") else {},
            })
        return result

    def call_tool(self, name: str, args: dict | None = None) -> str:
        """
        调用 MCP Server 上的指定工具。

        Args:
            name: 工具名称
            args: 工具参数字典

        Returns:
            str: 工具返回的文本结果
        """
        client = self._get_client()
        result = self._run_coro_threadsafe(client.call_tool(name, args or {}))

        if hasattr(result, "content") and result.content:
            texts = []
            for block in result.content:
                if hasattr(block, "text"):
                    texts.append(block.text)
                elif hasattr(block, "data"):
                    texts.append(str(block.data))
                else:
                    texts.append(str(block))
            return "\n".join(texts)
        return str(result)

    # ---- 资源（Resources） ----

    def list_resources(self) -> list[dict]:
        """列出 MCP Server 提供的所有资源"""
        client = self._get_client()
        resources = self._run_coro_threadsafe(client.list_resources())
        result = []
        for r in resources:
            result.append({
                "uri": str(r.uri) if hasattr(r, "uri") else "",
                "name": r.name if hasattr(r, "name") else "",
                "description": r.description if hasattr(r, "description") else "",
            })
        return result

    def read_resource(self, uri: str) -> str:
        """
        读取 MCP Server 上的指定资源。

        Args:
            uri: 资源 URI，如 "info://project"

        Returns:
            str: 资源内容
        """
        client = self._get_client()
        result = self._run_coro_threadsafe(client.read_resource(uri))
        if hasattr(result, "content") and result.content:
            texts = []
            for block in result.content:
                if hasattr(block, "text"):
                    texts.append(block.text)
                else:
                    texts.append(str(block))
            return "\n".join(texts)
        return str(result)

    # ---- 提示模板（Prompts） ----

    def list_prompts(self) -> list[dict]:
        """列出 MCP Server 提供的所有 prompt 模板"""
        client = self._get_client()
        prompts = self._run_coro_threadsafe(client.list_prompts())
        result = []
        for p in prompts:
            result.append({
                "name": p.name if hasattr(p, "name") else "",
                "description": p.description if hasattr(p, "description") else "",
            })
        return result

    def get_prompt(self, name: str, args: dict | None = None) -> str:
        """
        获取渲染后的 prompt 模板内容。

        Args:
            name: prompt 名称
            args: prompt 参数

        Returns:
            str: 渲染后的 prompt 文本
        """
        client = self._get_client()
        result = self._run_coro_threadsafe(client.get_prompt(name, args or {}))
        if hasattr(result, "messages") and result.messages:
            texts = []
            for msg in result.messages:
                content = msg.content if hasattr(msg, "content") else str(msg)
                if hasattr(content, "text"):
                    texts.append(content.text)
                else:
                    texts.append(str(content))
            return "\n".join(texts)
        return str(result)


# ==================== Demo ====================

if __name__ == "__main__":
    # 演示：连接本地 MCP Server，调用工具和读取资源
    server_path = os.path.join(os.path.dirname(__file__), "mcp_server.py")

    print("=" * 50)
    print("  MCP Client Demo —— 连接本地 MCP Server")
    print("=" * 50)

    with MCPClient(f"python {server_path}") as client:
        # 1. 列出工具
        print("\n[1] 可用工具列表:")
        for tool in client.list_tools():
            print(f"    - {tool['name']}: {tool['description']}")

        # 2. 调用工具
        print("\n[2] 调用 add(3, 5):")
        result = client.call_tool("add", {"a": 3, "b": 5})
        print(f"    结果: {result}")

        # 3. 调用时间工具
        print("\n[3] 调用 get_current_time():")
        result = client.call_tool("get_current_time", {})
        print(f"    结果: {result}")

        # 4. 调用文本统计
        print("\n[4] 调用 text_stats('Hello World from MCP!'):")
        result = client.call_tool("text_stats", {"text": "Hello World from MCP!"})
        print(f"    结果: {result}")

        # 5. 列出资源
        print("\n[5] 可用资源列表:")
        for res in client.list_resources():
            print(f"    - {res['uri']}: {res['name']}")

        # 6. 读取资源
        print("\n[6] 读取 info://project:")
        content = client.read_resource("info://project")
        print(f"    {content[:100]}...")

        # 7. 列出 prompts
        print("\n[7] 可用 Prompt 模板:")
        for p in client.list_prompts():
            print(f"    - {p['name']}: {p['description']}")

        # 8. 获取 prompt
        print("\n[8] 获取 explain_code prompt:")
        prompt = client.get_prompt("explain_code", {
            "code": "def hello(): return 'world'",
            "language": "python",
        })
        print(f"    {prompt[:150]}...")

    print("\nDemo 完成！")
