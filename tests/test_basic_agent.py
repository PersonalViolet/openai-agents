"""
SimpleQAAgent 测试

包含两类测试：
- 单元测试：验证初始化、历史管理等功能，不依赖 API
- 集成测试：实际调用 LLM API，需要设置 DEEPSEEK_API_KEY
"""

import os
import pytest

from src.simple_qa_agent import SimpleQAAgent


# ==================== 单元测试 ====================

class TestSimpleQAAgentInit:
    """测试初始化逻辑"""

    def test_init_with_valid_api_key(self):
        """有 API Key 时应正常初始化"""
        agent = SimpleQAAgent()
        assert agent.model == "deepseek-v4-flash"
        assert agent.system_prompt == "你是一个AI助手，请回答问题。"
        assert agent.conversation_history == []

    def test_init_without_api_key_raises_error(self, monkeypatch):
        """无 API Key 时应抛出 ValueError"""
        monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
        with pytest.raises(ValueError, match="DEEPSEEK_API_KEY"):
            SimpleQAAgent()

    def test_init_with_custom_model(self, monkeypatch):
        """可以指定自定义模型"""
        monkeypatch.setenv("DEEPSEEK_API_KEY", "test-key")
        agent = SimpleQAAgent(model="custom-model")
        assert agent.model == "custom-model"


class TestConversationHistory:
    """测试对话历史管理"""

    @pytest.fixture
    def agent(self):
        return SimpleQAAgent()

    def test_add_to_history(self, agent):
        """添加消息后历史应正确增长"""
        agent.add_to_history("user", "你好")
        agent.add_to_history("assistant", "你好！有什么可以帮助你的？")
        assert len(agent.conversation_history) == 2
        assert agent.conversation_history[0] == {"role": "user", "content": "你好"}

    def test_history_limit_10(self, agent):
        """历史超过 10 条时应只保留最近 10 条"""
        for i in range(15):
            agent.add_to_history("user", f"消息{i}")
        assert len(agent.conversation_history) == 10
        # 最早的消息应该是 "消息5"（索引5）
        assert agent.conversation_history[0]["content"] == "消息5"
        # 最新的消息应该是 "消息14"
        assert agent.conversation_history[-1]["content"] == "消息14"

    def test_clear_history(self, agent):
        """清空历史后应为空列表"""
        agent.add_to_history("user", "你好")
        agent.add_to_history("assistant", "你好")
        agent.clear_history()
        assert agent.conversation_history == []


# ==================== 集成测试（需要 API Key） ====================

@pytest.mark.integration
class TestSimpleQAAgentIntegration:
    """集成测试 —— 实际调用 LLM API"""

    @pytest.fixture
    def agent(self):
        return SimpleQAAgent()

    def test_chat_returns_non_empty(self, agent):
        """基本的问答应有非空返回"""
        answer = agent.chat("你好，请用一句话介绍自己")
        assert isinstance(answer, str)
        assert len(answer) > 0

    def test_conversation_coherence(self, agent):
        """多轮对话应能记住上下文"""
        agent.chat("我最喜欢的颜色是蓝色")
        answer = agent.chat("我刚刚说我喜欢的颜色是什么？")
        # 回答中应提及"蓝色"
        assert "蓝色" in answer or "蓝" in answer

    def test_multiple_questions_independent(self, agent):
        """连续提问均应返回有效结果"""
        questions = ["1+1等于几？", "Python是什么语言的缩写？"]
        for q in questions:
            answer = agent.chat(q)
            assert isinstance(answer, str)
            assert len(answer) > 0
