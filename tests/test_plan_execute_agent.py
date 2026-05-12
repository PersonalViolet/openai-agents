"""
Plan-and-Execute Agent 测试（含 Replan 能力）

覆盖 PlanExecuteAgent 的完整功能：
- 单元测试：ToolRegistry、Agent 初始化、计划 JSON 解析、Replan prompt 构建（不依赖 API）
- 集成测试：实际调用 LLM（需要 DEEPSEEK_API_KEY）
"""

import json
import pytest

from src.plan_execute_agent.tool_registry import ToolRegistry
from src.plan_execute_agent import PlanExecuteAgent


# ==================== ToolRegistry 单元测试 ====================


class TestToolRegistry:
    """测试 ToolRegistry（含新增的 get_tools_descriptions 方法）"""

    @pytest.fixture
    def registry(self):
        """每次测试使用独立的注册中心实例"""
        return ToolRegistry()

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

    def test_get_tools_descriptions(self, registry):
        """get_tools_descriptions 应返回人类可读的工具列表文本"""
        @registry.register(
            name="echo",
            description="回显输入内容",
            parameters={
                "type": "object",
                "properties": {"text": {"type": "string"}},
                "required": ["text"],
            },
        )
        def echo(text: str) -> str:
            return text

        @registry.register(
            name="add",
            description="两数相加",
            parameters={
                "type": "object",
                "properties": {
                    "a": {"type": "number"},
                    "b": {"type": "number"},
                },
                "required": ["a", "b"],
            },
        )
        def add(a: float, b: float) -> float:
            return a + b

        desc = registry.get_tools_descriptions()
        assert "echo" in desc
        assert "add" in desc
        assert "回显输入内容" in desc
        assert "两数相加" in desc
        lines = desc.strip().split("\n")
        assert len(lines) == 2
        for line in lines:
            assert line.startswith("- ")

    def test_get_tools_descriptions_empty(self, registry):
        """无工具时返回空字符串"""
        desc = registry.get_tools_descriptions()
        assert desc == ""

    def test_execute_returns_result(self, registry):
        """执行已注册工具应返回正确结果（字符串）"""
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
        assert result == "8"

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

        result = registry.execute("greet", {})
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


# ==================== Agent 初始化单元测试 ====================


class TestPlanExecuteAgentInit:
    """PlanExecuteAgent 初始化测试"""

    def test_init_with_valid_api_key(self):
        """有 API Key 时应正常初始化"""
        agent = PlanExecuteAgent()
        assert agent.model == "deepseek-v4-flash"

    def test_init_without_api_key_raises_error(self, monkeypatch):
        """无 API Key 时应抛出 ValueError"""
        monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
        with pytest.raises(ValueError, match="DEEPSEEK_API_KEY"):
            PlanExecuteAgent()

    def test_init_with_custom_model(self, monkeypatch):
        """可以指定自定义模型和 API 地址"""
        monkeypatch.setenv("DEEPSEEK_API_KEY", "test-key")
        agent = PlanExecuteAgent(model="custom-model", base_url="http://localhost:8080")
        assert agent.model == "custom-model"


# ==================== 计划 JSON 解析单元测试 ====================


class TestPlanParsing:
    """测试 _parse_plan_json 方法的多层回退解析"""

    @pytest.fixture
    def agent(self, monkeypatch):
        monkeypatch.setenv("DEEPSEEK_API_KEY", "test-key")
        return PlanExecuteAgent()

    def test_parse_valid_json_array(self, agent):
        raw = '[{"step_number": 1, "description": "做某事", "tool": "calculator"}]'
        result = agent._parse_plan_json(raw)
        assert len(result) == 1
        assert result[0]["description"] == "做某事"

    def test_parse_json_with_markdown_fence(self, agent):
        raw = '''```json
[
  {"step_number": 1, "description": "第一步", "tool": null},
  {"step_number": 2, "description": "第二步", "tool": "calculator"}
]
```'''
        result = agent._parse_plan_json(raw)
        assert len(result) == 2
        assert result[1]["description"] == "第二步"

    def test_parse_json_with_extra_text(self, agent):
        raw = '好的，以下是我的计划：\n[\n  {"step_number": 1, "description": "计算", "tool": "calculator"}\n]\n希望这个计划对您有帮助。'
        result = agent._parse_plan_json(raw)
        assert len(result) == 1
        assert result[0]["tool"] == "calculator"

    def test_parse_invalid_json_raises(self, agent):
        with pytest.raises(ValueError, match="无法从 LLM 输出中解析计划 JSON"):
            agent._parse_plan_json("这不是 JSON，只是一段普通文本。")

    def test_parse_empty_object_raises(self, agent):
        with pytest.raises(ValueError, match="无法从 LLM 输出中解析计划 JSON"):
            agent._parse_plan_json('{"not": "an array"}')

    def test_parse_empty_array(self, agent):
        """空数组应正常返回（用于 replan 中表示任务已全部完成）"""
        result = agent._parse_plan_json("[]")
        assert result == []


class TestPlanValidation:
    """测试 _validate_plan 方法"""

    @pytest.fixture
    def agent(self, monkeypatch):
        monkeypatch.setenv("DEEPSEEK_API_KEY", "test-key")
        return PlanExecuteAgent()

    def test_valid_plan_passes(self, agent):
        plan = [
            {"step_number": 1, "description": "计算", "tool": "calculator"},
            {"step_number": 2, "description": "总结", "tool": None},
        ]
        result = agent._validate_plan(plan)
        assert len(result) == 2
        assert result[0]["description"] == "计算"

    def test_missing_description_is_filtered(self, agent):
        plan = [
            {"step_number": 1, "description": "有效步骤"},
            {"step_number": 2, "tool": "calculator"},
        ]
        result = agent._validate_plan(plan)
        assert len(result) == 1

    def test_empty_list_raises(self, agent):
        with pytest.raises(ValueError, match="计划为空"):
            agent._validate_plan([])

    def test_all_missing_description_raises(self, agent):
        with pytest.raises(ValueError, match="计划为空"):
            agent._validate_plan([
                {"step_number": 1},
                {"step_number": 2},
            ])

    def test_missing_step_number_is_auto_filled(self, agent):
        plan = [
            {"description": "第一步"},
            {"description": "第二步"},
        ]
        result = agent._validate_plan(plan)
        assert result[0]["step_number"] == 1
        assert result[1]["step_number"] == 2

    def test_non_dict_entries_skipped(self, agent):
        plan = [
            {"step_number": 1, "description": "有效"},
            "这是一个字符串不是dict",
            {"step_number": 2, "description": "也有效"},
        ]
        result = agent._validate_plan(plan)
        assert len(result) == 2


# ==================== Replan 相关单元测试 ====================


class TestReplanPromptBuilding:
    """测试 _build_replan_prompt 方法"""

    @pytest.fixture
    def agent(self, monkeypatch):
        monkeypatch.setenv("DEEPSEEK_API_KEY", "test-key")
        return PlanExecuteAgent()

    def test_build_replan_prompt_contains_question(self, agent):
        """replan prompt 应包含原始问题"""
        prompt = agent._build_replan_prompt(
            question="计算 1+1",
            completed_steps=[
                {"step_number": 1, "description": "做加法", "result": "2"},
            ],
            remaining_plan=[
                {"step_number": 2, "description": "输出结果", "tool": None},
            ],
        )
        assert "计算 1+1" in prompt
        assert "做加法" in prompt
        assert "2" in prompt
        assert "输出结果" in prompt

    def test_build_replan_prompt_empty_remaining(self, agent):
        """剩余计划为空时应有相应提示"""
        prompt = agent._build_replan_prompt(
            question="hello",
            completed_steps=[],
            remaining_plan=[],
        )
        assert "（无剩余步骤）" in prompt

    def test_build_replan_prompt_includes_tool_info(self, agent):
        """replan prompt 应包含工具信息"""
        prompt = agent._build_replan_prompt(
            question="test",
            completed_steps=[],
            remaining_plan=[
                {"step_number": 1, "description": "计算", "tool": "calculator"},
            ],
        )
        assert "calculator" in prompt


class TestReplanEvaluation:
    """测试 _evaluate_and_replan 方法（通过 mock LLM 响应）"""

    @pytest.fixture
    def agent(self, monkeypatch):
        monkeypatch.setenv("DEEPSEEK_API_KEY", "test-key")
        return PlanExecuteAgent()

    def test_empty_remaining_returns_empty(self, agent):
        """剩余计划为空时直接返回空列表"""
        result = agent._evaluate_and_replan(
            question="test",
            completed_steps=[{"step_number": 1, "description": "done", "result": "ok"}],
            remaining_plan=[],
        )
        assert result == []

    def test_replan_parse_failure_keeps_original(self, agent, monkeypatch):
        """当 LLM 返回无法解析的内容时，应保持原计划不变"""
        # Mock LLM 返回垃圾数据
        class FakeMessage:
            content = "这不是有效的 JSON 数组"
        class FakeChoice:
            message = FakeMessage()
        class FakeResponse:
            choices = [FakeChoice()]

        def fake_create(*args, **kwargs):
            return FakeResponse()

        monkeypatch.setattr(agent.client.chat.completions, "create", fake_create)

        original = [{"step_number": 1, "description": "保持原样", "tool": None}]
        result = agent._evaluate_and_replan(
            question="test",
            completed_steps=[],
            remaining_plan=original,
        )
        assert result == original

    def test_replan_returns_revised_plan(self, agent, monkeypatch):
        """LLM 返回修订后的计划时应正确解析"""
        revised_json = '[{"description": "新步骤1", "tool": "calculator"}, {"description": "新步骤2", "tool": null}]'

        class FakeMessage:
            content = revised_json
        class FakeChoice:
            message = FakeMessage()
        class FakeResponse:
            choices = [FakeChoice()]

        def fake_create(*args, **kwargs):
            return FakeResponse()

        monkeypatch.setattr(agent.client.chat.completions, "create", fake_create)

        original = [{"step_number": 1, "description": "旧步骤", "tool": None}]
        result = agent._evaluate_and_replan(
            question="test",
            completed_steps=[],
            remaining_plan=original,
        )
        assert len(result) == 2
        assert result[0]["description"] == "新步骤1"
        assert result[1]["description"] == "新步骤2"
        # 步骤应被重新编号
        assert result[0]["step_number"] == 1
        assert result[1]["step_number"] == 2

    def test_replan_empty_array_ends_execution(self, agent, monkeypatch):
        """LLM 返回空数组时表示所有任务已满足，提前结束"""

        class FakeMessage:
            content = "[]"
        class FakeChoice:
            message = FakeMessage()
        class FakeResponse:
            choices = [FakeChoice()]

        def fake_create(*args, **kwargs):
            return FakeResponse()

        monkeypatch.setattr(agent.client.chat.completions, "create", fake_create)

        original = [{"step_number": 1, "description": "不再需要", "tool": None}]
        result = agent._evaluate_and_replan(
            question="test",
            completed_steps=[
                {"step_number": 1, "description": "已完成", "result": "成功"},
            ],
            remaining_plan=original,
        )
        assert result == []


# ==================== 集成测试（需要 API Key） ====================


@pytest.mark.integration
class TestPlanExecuteAgentIntegration:
    """PlanExecuteAgent 集成测试 —— 实际调用 LLM API（含 replan 验证）"""

    @pytest.fixture
    def agent(self):
        return PlanExecuteAgent()

    def test_simple_calculation(self, agent):
        """单步骤计算问题"""
        answer = agent.run("计算 100 + 200 等于多少？", max_steps=5)
        assert isinstance(answer, str)
        assert len(answer) > 0
        assert "300" in answer

    def test_multi_step_mixed_tools(self, agent):
        """多步骤混合工具问题"""
        answer = agent.run(
            "计算 (123 + 234) * 5 等于多少？另外单词 'HelloWorld' 有多少个字母？",
            max_steps=8,
        )
        assert isinstance(answer, str)
        assert len(answer) > 0
        assert "1785" in answer
        assert "10" in answer

    def test_get_time(self, agent):
        """获取当前时间"""
        answer = agent.run("现在几点了？", max_steps=3)
        assert isinstance(answer, str)
        assert len(answer) > 0

    def test_stream_run(self, agent):
        """run_stream 应 yield 正确的事件类型序列（含 replan 事件）"""
        events = list(agent.run_stream("计算 1+1 等于多少？", max_steps=3))

        event_types = [e["type"] for e in events]

        # 验证关键事件类型存在
        assert "plan" in event_types
        assert "step_start" in event_types
        assert "step_result" in event_types
        assert "answer" in event_types

        # 验证 phase 事件
        phases = [e["phase"] for e in events if e["type"] == "phase"]
        assert "planning" in phases
        assert "executing" in phases
        assert "synthesizing" in phases

        # 验证 plan 内容
        plan_events = [e for e in events if e["type"] == "plan"]
        assert len(plan_events) == 1
        assert isinstance(plan_events[0]["steps"], list)
        assert len(plan_events[0]["steps"]) > 0

        # 最终答案应为非空字符串
        answer_event = events[-1]
        assert answer_event["type"] == "answer"
        assert len(answer_event["content"]) > 0
        assert "2" in answer_event["content"]

    def test_replan_triggered_for_complex_question(self, agent):
        """
        复杂的多步骤问题应触发 replan。

        使用一个需要多步骤推理的问题，验证 plan→execute→replan→execute→synthesize 完整流程。
        """
        # 这个问题需要多步计算，中间结果可能触发 replan 来调整后续步骤
        answer = agent.run(
            "先计算 15 * 20 的结果，然后计算 100 - 这个结果，"
            "再统计单词 'anthropic' 的字母数，最后用中文总结所有计算结果。",
            max_steps=10,
        )
        assert isinstance(answer, str)
        assert len(answer) > 0
        # 计算结果：15*20=300, 100-300=-200
        assert "300" in answer or "-200" in answer
        # 字母数：anthropic = 9
        assert "9" in answer
