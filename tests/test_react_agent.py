"""
ReAct Agent 测试

覆盖两个版本的 ReAct Agent：
- simple_react_agent（旧版，基于正则解析）
- react_agent（新版，基于 OpenAI function calling）

包含：
- 单元测试：ToolRegistry、Agent 初始化（不依赖 API）
- 集成测试：实际调用 LLM（需要 DEEPSEEK_API_KEY）
"""

import json
import pytest

# ==================== 新版 ToolRegistry 单元测试 ====================

from src.react_agent.tool_registry import ToolRegistry as NewToolRegistry


class TestNewToolRegistry:
    """测试新版 ToolRegistry（function calling 格式）"""

    @pytest.fixture
    def registry(self):
        """每次测试使用独立的注册中心实例"""
        return NewToolRegistry()

    def test_register_and_get_definitions(self, registry):
        """注册工具后，get_tools_definitions 应返回 OpenAI function calling 格式"""

        @registry.register(
            name="echo",
            description="回显输入内容",
            parameters={
                "type": "object",
                "properties": {"text": {"type": "string", "description": "要回显的文本"}},
                "required": ["text"],
            },
        )
        def echo(text: str) -> str:
            return text

        definitions = registry.get_tools_definitions()
        assert len(definitions) == 1
        assert definitions[0]["type"] == "function"
        assert definitions[0]["function"]["name"] == "echo"
        assert definitions[0]["function"]["description"] == "回显输入内容"
        assert "text" in definitions[0]["function"]["parameters"]["properties"]

    def test_execute_returns_result(self, registry):
        """执行已注册工具应返回正确结果"""

        @registry.register(
            name="add",
            description="两数相加",
            parameters={
                "type": "object",
                "properties": {
                    "a": {"type": "number", "description": "加数1"},
                    "b": {"type": "number", "description": "加数2"},
                },
                "required": ["a", "b"],
            },
        )
        def add(a: float, b: float) -> float:
            return a + b

        result = registry.execute("add", {"a": 3, "b": 5})
        assert result == "8"  # 结果被转为字符串

    def test_execute_nonexistent_tool(self, registry):
        """执行不存在的工具应返回错误信息"""
        result = registry.execute("nonexistent", {})
        assert "不存在" in result

    def test_execute_with_bad_args(self, registry):
        """传入错误参数时应返回错误信息"""

        @registry.register(
            name="greet",
            description="打招呼",
            parameters={
                "type": "object",
                "properties": {"name": {"type": "string"}},
                "required": ["name"],
            },
        )
        def greet(name: str) -> str:
            return f"你好, {name}"

        result = registry.execute("greet", {})  # 缺少 name 参数
        assert "工具执行失败" in result

    def test_register_multiple_tools(self, registry):
        """注册多个工具应全部出现在定义中"""

        @registry.register(
            name="t1", description="工具1",
            parameters={"type": "object", "properties": {}, "required": []}
        )
        def t1():
            return "t1"

        @registry.register(
            name="t2", description="工具2",
            parameters={"type": "object", "properties": {}, "required": []}
        )
        def t2():
            return "t2"

        definitions = registry.get_tools_definitions()
        assert len(definitions) == 2
        names = [d["function"]["name"] for d in definitions]
        assert "t1" in names
        assert "t2" in names


# ==================== 旧版 ToolRegistry 单元测试 ====================

from src.simple_react_agent.tool_registry import ToolRegistry as OldToolRegistry


class TestOldToolRegistry:
    """测试旧版 ToolRegistry（字符串描述格式）"""

    @pytest.fixture
    def registry(self):
        return OldToolRegistry()

    def test_register_and_get_desc(self, registry):
        """注册工具后描述应包含工具名和说明"""

        @registry.register(name="echo", description="回显工具，参数: {'text': '字符串'}")
        def echo(text: str) -> str:
            return text

        desc = registry.get_tools_desc()
        assert "echo" in desc
        assert "回显" in desc

    def test_execute_with_json_string(self, registry):
        """旧版 execute 接收 JSON 字符串参数"""

        @registry.register(name="add", description="加法")
        def add(a: float, b: float) -> float:
            return a + b

        result = registry.execute("add", '{"a": 10, "b": 20}')
        assert result == 30  # 注意：旧版直接返回函数返回值，不转字符串

    def test_execute_with_invalid_json(self, registry):
        """传入非法 JSON 时应返回错误"""

        @registry.register(name="test", description="测试")
        def test(x: int) -> int:
            return x

        result = registry.execute("test", "这不是json")
        assert "工具执行失败" in result

    def test_execute_nonexistent_tool(self, registry):
        """执行不存在的工具应返回错误"""
        result = registry.execute("ghost", "{}")
        assert "不存在" in result


# ==================== Agent 初始化单元测试 ====================

from src.simple_react_agent.llm_client import LLMClient
from src.simple_react_agent.react_engine import ReActAgent as OldReActAgent
from src.react_agent import ReactAgent as NewReactAgent


class TestOldReActAgentInit:
    """旧版 ReActAgent 初始化测试"""

    def test_init_with_llm_client(self):
        """传入 LLMClient 实例后应正常初始化"""
        llm = LLMClient()
        agent = OldReActAgent(llm)
        assert agent.llm is llm


class TestNewReactAgentInit:
    """新版 ReactAgent 初始化测试"""

    def test_init_with_valid_api_key(self):
        """有 API Key 时应正常初始化"""
        agent = NewReactAgent()
        assert agent.model == "deepseek-v4-flash"

    def test_init_without_api_key_raises_error(self, monkeypatch):
        """无 API Key 时应抛出错误"""
        monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
        with pytest.raises(ValueError, match="DEEPSEEK_API_KEY"):
            NewReactAgent()

    def test_init_with_custom_model(self, monkeypatch):
        """可以指定自定义模型和 API 地址"""
        monkeypatch.setenv("DEEPSEEK_API_KEY", "test-key")
        agent = NewReactAgent(model="custom-model", base_url="http://localhost:8080")
        assert agent.model == "custom-model"


class TestLLMClientInit:
    """LLMClient（旧版 LLM 封装）初始化测试"""

    def test_init_with_valid_api_key(self):
        """有 API Key 时应正常初始化"""
        client = LLMClient()
        assert client.model == "deepseek-v4-flash"
        assert client.system_prompt == "你是一个AI助手，请回答问题。"

    def test_init_without_api_key_raises_error(self, monkeypatch):
        """无 API Key 时应抛出错误"""
        monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
        with pytest.raises(ValueError, match="DEEPSEEK_API_KEY"):
            LLMClient()


# ==================== 集成测试（需要 API Key） ====================


@pytest.mark.integration
class TestOldReActAgentIntegration:
    """旧版 ReActAgent 集成测试"""

    def test_get_length_tool(self):
        """测试调用 get_length 工具：询问单词字母数"""
        llm = LLMClient()
        agent = OldReActAgent(llm)
        answer = agent.run("单词 'HelloWorld' 有多少个字母？")
        assert isinstance(answer, str)
        assert len(answer) > 0
        # 答案中应包含正确结果 10 或 "10"
        assert "10" in answer

    def test_calculator_tool(self):
        """测试调用 calculator 工具：计算数学表达式"""
        llm = LLMClient()
        agent = OldReActAgent(llm)
        answer = agent.run("计算 100 + 200 * 3 等于多少？")
        assert isinstance(answer, str)
        assert "700" in answer


@pytest.mark.integration
class TestNewReactAgentIntegration:
    """新版 ReactAgent 集成测试（function calling 模式）"""

    @pytest.fixture
    def agent(self):
        return NewReactAgent()

    def test_get_length_tool(self, agent):
        """测试 function calling 调用 get_length"""
        answer = agent.run("单词 'Supercalifragilisticexpialidocious' 有多少个字母？")
        assert isinstance(answer, str)
        assert len(answer) > 0
        assert "34" in answer

    def test_calculator_tool(self, agent):
        """测试 function calling 调用 calculator"""
        answer = agent.run("计算 (123 + 234) * 5 等于多少？")
        assert isinstance(answer, str)
        assert "1785" in answer

    def test_get_time_tool(self, agent):
        """测试 function calling 调用 get_time"""
        answer = agent.run("现在几点了？")
        assert isinstance(answer, str)
        assert len(answer) > 0

    def test_multi_turn_reasoning(self, agent):
        """需要多步推理的问题也能正确处理"""
        answer = agent.run(
            "单词 'Claude' 有6个字母，单词 'Anthropic' 有9个字母，"
            "这两个单词的字母总数乘以3等于多少？"
        )
        assert isinstance(answer, str)
        assert "45" in answer  # (6+9)*3 = 45
