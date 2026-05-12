"""
工具注册中心 —— 管理工具的定义、注册和执行。

使用 OpenAI function calling 的 JSON Schema 格式定义工具参数。
与 react_agent 版本相比，新增 get_tools_descriptions() 方法，
用于在 Plan-and-Execute 的计划阶段以文本形式向 LLM 描述可用工具。
"""

import json
from datetime import datetime


class ToolRegistry:
    """工具注册中心，负责管理、注册和执行工具"""

    def __init__(self):
        # 内部存储: name -> {"func": callable, "schema": OpenAI工具定义}
        self._tools: dict[str, dict] = {}

    def register(self, name: str, description: str, parameters: dict):
        """
        装饰器：注册一个工具函数。

        Args:
            name: 工具名称（LLM 会以此识别要调用的工具）
            description: 工具功能描述（LLM 据此判断何时使用该工具）
            parameters: 参数 JSON Schema，格式遵循 OpenAI function calling 规范
                例: {"type": "object", "properties": {...}, "required": [...]}
        """
        def decorator(func):
            self._tools[name] = {
                "func": func,
                "schema": {
                    "type": "function",
                    "function": {
                        "name": name,
                        "description": description,
                        "parameters": parameters,
                    },
                },
            }
            return func

        return decorator

    def get_tools_definitions(self) -> list[dict]:
        """
        获取所有已注册工具的 OpenAI function calling 定义。

        Returns:
            list[dict]: 可直接传给 chat.completions.create(tools=...) 的工具列表
        """
        return [info["schema"] for info in self._tools.values()]

    def get_tools_descriptions(self) -> str:
        """
        获取所有工具的文本描述列表。

        用于 Plan-and-Execute 的计划阶段：此时不启用 function calling，
        需要通过文本告知 LLM 有哪些工具可用，以便 LLM 在计划中安排工具调用。

        Returns:
            str: 每行一个工具的文本描述，格式为 "- 工具名: 功能描述"
        """
        lines = []
        for name, info in self._tools.items():
            desc = info["schema"]["function"]["description"]
            lines.append(f"- {name}: {desc}")
        return "\n".join(lines)

    def execute(self, tool_name: str, arguments: dict) -> str:
        """
        按名称执行工具，返回字符串结果。

        Args:
            tool_name: 工具名称
            arguments: 工具参数字典（已从 JSON 反序列化）

        Returns:
            str: 工具执行结果（总是字符串，便于拼入消息中）
        """
        if tool_name not in self._tools:
            return f"错误：工具 '{tool_name}' 不存在"

        try:
            result = self._tools[tool_name]["func"](**arguments)
            return str(result)
        except Exception as e:
            return f"错误：工具执行失败 — {str(e)}"


# 全局单例 —— 整个应用共享同一个工具注册中心
registry = ToolRegistry()


# ==================== 内置工具 ====================

@registry.register(
    name="calculator",
    description="计算数学表达式的值。支持加减乘除、括号等基本运算。",
    parameters={
        "type": "object",
        "properties": {
            "expression": {
                "type": "string",
                "description": "要计算的数学表达式，例如 '(123 + 234) * 5'",
            }
        },
        "required": ["expression"],
    },
)
def calculator(expression: str) -> str:
    """计算器工具"""
    try:
        return str(eval(expression))
    except Exception:
        return "计算出错，请检查表达式是否合法"


@registry.register(
    name="get_length",
    description="获取字符串的字符长度。用于统计单词字母数、文本长度等场景。",
    parameters={
        "type": "object",
        "properties": {
            "text": {"type": "string", "description": "需要计算长度的字符串"}
        },
        "required": ["text"],
    },
)
def get_length(text: str) -> int:
    """字符串长度工具"""
    return len(text)


@registry.register(
    name="get_time",
    description="获取当前系统日期和时间。不需要任何参数。",
    parameters={"type": "object", "properties": {}, "required": []},
)
def get_time() -> str:
    """当前时间工具"""
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")

@registry.register(
        name="get_weather",
        description="获取指定城市的天气信息",
        parameters={
            "type": "object",
            "properties": {
                "city": {"type": "string", "description": "要查询的城市名称"}
            },
            "required": ["city"]
        }
)
def get_weather(city: str) -> str:
    """天气查询工具"""
    # 模拟从天气 API 获取天气信息
    return f"{city} 的天气是晴天，温度为 25°C。"
