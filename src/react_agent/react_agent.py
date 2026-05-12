"""
现代 ReAct Agent —— 基于 OpenAI function calling 实现

与旧版（simple_react_agent）的核心区别：
1. 使用原生 function calling（tools 参数），无需正则解析 AI 文本输出
2. 使用标准的 messages 列表维护对话上下文，而非拼接字符串
3. 工具调用由模型自主决策，更稳定可靠
4. 支持多工具并行调用（单轮可调用多个工具）
"""

import json
import os
import sys
from openai import OpenAI
from dotenv import load_dotenv

from tool_registry import registry

load_dotenv()


def _safe_print(*args, **kwargs):
    """
    安全打印函数。

    处理 Windows 控制台 GBK 编码不支持某些字符（如 emoji）的问题。
    """
    try:
        print(*args, **kwargs)
    except UnicodeEncodeError:
        # 将无法编码的字符替换为 ?
        safe_args = []
        for arg in args:
            if isinstance(arg, str):
                arg = arg.encode(sys.stdout.encoding or "gbk", errors="replace").decode(
                    sys.stdout.encoding or "gbk"
                )
            safe_args.append(arg)
        print(*safe_args, **kwargs)


# 系统提示词 —— 引导模型以 ReAct 模式思考
SYSTEM_PROMPT = """你是一个有能力使用工具的 AI 助手。
遇到需要计算、查询或获取信息的问题时，请主动调用相关工具来获取准确结果。

工作流程：
1. 分析用户问题，判断是否需要调用工具
2. 如需工具，调用对应的函数获取数据
3. 根据工具返回结果进行推理
4. 最终用中文给出清晰完整的回答

注意：
- 可以在一轮中同时调用多个独立的工具
- 每次工具调用后，仔细分析返回结果再决定下一步"""


class ReactAgent:
    """
    现代 ReAct Agent。

    使用 OpenAI 的 function calling 机制实现 ReAct 循环：
    Thought（思考）→ Action（调用工具）→ Observation（观察结果）→ 循环直到得出最终答案
    """

    def __init__(
        self,
        model: str = "deepseek-v4-flash",
        api_key: str | None = None,
        base_url: str = "https://api.deepseek.com",
    ):
        """
        初始化 Agent。

        Args:
            model: 模型名称
            api_key: API 密钥，不传则从环境变量 DEEPSEEK_API_KEY 读取
            base_url: API 地址
        """
        api_key = api_key or os.getenv("DEEPSEEK_API_KEY")
        if not api_key:
            raise ValueError("未设置 DEEPSEEK_API_KEY 环境变量")

        self.client = OpenAI(api_key=api_key, base_url=base_url)
        self.model = model

    def run(self, question: str, max_turns: int = 5) -> str:
        """
        运行 ReAct 循环，处理用户问题。

        Args:
            question: 用户问题
            max_turns: 最大思考轮数，防止无限循环

        Returns:
            str: 模型的最终回答
        """
        # 初始化消息列表 —— 标准的多轮对话格式
        messages: list[dict] = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": question},
        ]

        # 获取所有已注册工具的定义（OpenAI function calling 格式）
        tools = registry.get_tools_definitions()

        for turn in range(max_turns):
            _safe_print(f"\n{'='*20} 第 {turn + 1} 轮思考 {'='*20}")

            # 调用 LLM，传入工具定义
            response = self.client.chat.completions.create(
                model=self.model,
                messages=messages,
                tools=tools,
                temperature=0.7,
            )

            message = response.choices[0].message

            # 情况1：模型调用了工具（tool_calls 非空）
            if message.tool_calls:
                # 将助手消息（含 tool_calls）加入对话历史
                # exclude_none=True 避免 content=None 出现在消息中
                messages.append(message.model_dump(exclude_none=True))

                for tool_call in message.tool_calls:
                    tool_name = tool_call.function.name
                    # arguments 是 JSON 字符串，需要反序列化为 dict
                    tool_args = json.loads(tool_call.function.arguments)

                    _safe_print(f"[调用] 工具: {tool_name}")
                    _safe_print(f"   参数: {json.dumps(tool_args, ensure_ascii=False)}")

                    # 执行工具
                    result = registry.execute(tool_name, tool_args)
                    _safe_print(f"[结果] 工具返回: {result}")

                    # 将工具执行结果（role="tool"）加入对话历史
                    messages.append({
                        "role": "tool",
                        "tool_call_id": tool_call.id,
                        "content": result,
                    })

            # 情况2：模型直接给出文本回复（无 tool_calls），表示推理完成
            else:
                answer = message.content or ""
                _safe_print(f"[回答] 最终回答:\n{answer}")
                return answer

        # 超出最大轮数仍未得出最终答案
        return "思考超时，任务失败。请尝试简化问题后重试。"

    def run_stream(self, question: str, max_turns: int = 5):
        """
        流式运行 ReAct 循环（生成器版本）。

        Yields:
            dict: 每步的状态信息
                {"type": "tool_call", "name": ..., "args": ..., "result": ...}
                {"type": "answer", "content": ...}
                {"type": "timeout"}
        """
        messages: list[dict] = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": question},
        ]

        tools = registry.get_tools_definitions()

        for turn in range(max_turns):
            response = self.client.chat.completions.create(
                model=self.model,
                messages=messages,
                tools=tools,
                temperature=0.7,
            )

            message = response.choices[0].message

            if message.tool_calls:
                messages.append(message.model_dump(exclude_none=True))

                for tool_call in message.tool_calls:
                    tool_name = tool_call.function.name
                    tool_args = json.loads(tool_call.function.arguments)
                    result = registry.execute(tool_name, tool_args)

                    yield {
                        "type": "tool_call",
                        "name": tool_name,
                        "args": tool_args,
                        "result": result,
                    }

                    messages.append({
                        "role": "tool",
                        "tool_call_id": tool_call.id,
                        "content": result,
                    })
            else:
                answer = message.content or ""
                yield {"type": "answer", "content": answer}
                return

        yield {"type": "timeout", "content": "思考超时，任务失败"}

if __name__ == "__main__":
    agent = ReactAgent()
    question = "请计算 (123 + 234) * 5 的值，并告诉我结果。另外再告诉我dwajiogwamdwao字符串长度是多少？还有现在的时间是几点"
    answer = agent.run(question)
    print(f"\n最终回答: {answer}")