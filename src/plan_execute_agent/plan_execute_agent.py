"""
Plan-and-Execute Agent —— 先制定完整计划，逐步执行，每步后评估是否需要修订计划（Replan），最后综合答案。

与 ReAct 模式（交错思考与行动）的核心区别：
1. 计划与执行分离：先生成步骤列表，再逐一执行
2. 计划阶段不使用 function calling，而是通过文本描述让 LLM 输出 JSON 计划
3. 执行阶段每个步骤独立进行，前序步骤的结果作为后续步骤的上下文
4. **Replan**：每步执行后，LLM 评估已完成的步骤结果，判断剩余计划是否需要修订
5. 最后有独立的综合阶段，将所有步骤结果汇总为流畅的最终答案

适用场景：需要多步骤推理的复杂问题，步骤之间有依赖关系，且中间结果可能改变后续计划。
"""

import json
import os
import re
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
        safe_args = []
        for arg in args:
            if isinstance(arg, str):
                arg = arg.encode(sys.stdout.encoding or "gbk", errors="replace").decode(
                    sys.stdout.encoding or "gbk"
                )
            safe_args.append(arg)
        print(*safe_args, **kwargs)


# ==================== 四个阶段的 System Prompt ====================

PLANNING_SYSTEM_PROMPT = """你是一个擅长分析问题和制定执行计划的 AI 助手。

你的任务：阅读用户的问题，将其拆解为按顺序执行的步骤序列，并输出 JSON 格式的计划。

规则：
1. 每个步骤必须清晰、具体、可执行
2. 每个步骤需指定是否需要调用工具，如果需要则给出工具名称，不需要则 tool 设为 null
3. 不需要工具的步骤（如纯推理、总结），tool 字段设为 null
4. 步骤之间应保持逻辑顺序，后面的步骤可以依赖前面步骤的结果
5. 仅输出 JSON 数组，不得包含任何解释、markdown 代码块标记或其他文字
6. 你知道的工具如caculator可以识别，但请勿使用其他工具。你不知道的工具，不能随意猜测工具名称并赋值给tool字段，请直接设为null

输出格式示例：
[
  {"step_number": 1, "description": "计算 (123+234) 的结果", "tool": null},
  {"step_number": 2, "description": "将上一步结果乘以 5", "tool": null},
  {"step_number": 3, "description": "检查单词 hello 的字母数", "tool": null},
  {"step_number": 4, "description": "用中文总结所有计算结果", "tool": null}
]"""

EXECUTION_SYSTEM_PROMPT = """你是一个执行具体任务步骤的 AI 助手。

你会收到一个待执行的步骤描述，以及可选的上下文信息（前面步骤的结果）。

工作方式：
1. 仔细阅读步骤描述，理解需要完成什么
2. 如果需要计算、查询或获取信息，请主动调用工具
3. 执行完成后，用中文输出该步骤的执行结果
4. 结果应简洁清晰，只包含与本步骤相关的内容"""

REPLAN_SYSTEM_PROMPT = """你是一个擅长根据执行反馈修订计划的 AI 助手。

你会收到：
1. 用户的原始问题
2. 已经完成的步骤及其执行结果
3. 当前计划中尚未执行的剩余步骤

你的任务：基于已完成步骤的结果，判断剩余计划是否需要修订，并输出修订后的剩余步骤（JSON 数组格式）。

评估准则：
- 如果已完成步骤的结果表明原计划的后续步骤不再必要，可以移除它们
- 如果已完成步骤的结果揭示了新信息（如计算出一个关键数值），后续步骤可以利用这些信息
- 如果已完成步骤的结果表明原计划有误，可以重写后续步骤
- 如果剩余计划仍然合理，原样输出即可
- 如果所有任务已经完成，输出空数组 []

重要规则：
1. 只输出尚未执行的步骤（不要包含已完成的步骤）
2. 步骤编号从 1 开始重新编排
3. 仅输出 JSON 数组，不得包含任何解释或 markdown 代码块标记"""

SYNTHESIS_SYSTEM_PROMPT = """你是一个擅长整合信息的 AI 助手。

你会收到用户原始问题以及所有执行步骤的结果。请综合这些信息，用中文给出一个完整、清晰、准确的最终答案。

要求：
- 直接回答用户的问题
- 引用步骤中的具体数据
- 逻辑连贯，语气自然"""


# ==================== PlanExecuteAgent 类 ====================

class PlanExecuteAgent:
    """
    Plan-and-Execute Agent（含 Replan 能力）。

    将问题解决分为四个阶段：
    1. Plan（计划）：分析问题，生成 JSON 格式的步骤列表
    2. Execute（执行）：逐步执行每个步骤，使用 function calling 调用工具
    3. Replan（修订计划）：每步执行后，评估结果，必要时修订剩余计划
    4. Synthesize（综合）：汇总所有步骤结果，生成最终答案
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

    # ========== 阶段一：制定计划 ==========

    def _build_planning_prompt(self, question: str) -> str:
        """构建计划阶段的用户消息，包含可用工具列表和用户问题"""
        tool_descriptions = registry.get_tools_descriptions()
        if tool_descriptions:
            tools_section = f"可用工具列表：\n{tool_descriptions}\n"
        else:
            tools_section = ""

        return f"""{tools_section}用户问题：{question}

请制定执行计划（仅输出 JSON 数组）："""

    def _parse_plan_json(self, raw_text: str) -> list[dict]:
        """
        从 LLM 原始输出中提取并解析计划 JSON。

        采用多层回退策略，提高解析鲁棒性：
        1. 直接解析整个文本
        2. 提取 markdown code fence 中的内容
        3. 提取文本中首个 JSON 数组
        """
        raw_text = raw_text.strip()

        # 尝试 1: 直接解析
        try:
            result = json.loads(raw_text)
            if isinstance(result, list):
                return result
        except json.JSONDecodeError:
            pass

        # 尝试 2: 提取 markdown code fence 中的 JSON
        match = re.search(r"```(?:json)?\s*([\s\S]*?)```", raw_text)
        if match:
            try:
                result = json.loads(match.group(1).strip())
                if isinstance(result, list):
                    return result
            except json.JSONDecodeError:
                pass

        # 尝试 3: 提取文本中首个 JSON 数组
        match = re.search(r"\[[\s\S]*\]", raw_text)
        if match:
            try:
                result = json.loads(match.group(0))
                if isinstance(result, list):
                    return result
            except json.JSONDecodeError:
                pass

        raise ValueError(f"无法从 LLM 输出中解析计划 JSON，原始输出前 300 字符:\n{raw_text[:300]}")

    def _validate_plan(self, plan: list[dict]) -> list[dict]:
        """
        验证并清洗计划格式。

        确保每个步骤至少包含 description 字段，自动补全缺失字段。
        """
        if not isinstance(plan, list):
            raise ValueError(f"计划格式错误：期望 JSON 数组，实际得到 {type(plan)}")
        if not plan:
            raise ValueError("计划为空或所有步骤均缺少 description 字段")

        validated = []
        for i, step in enumerate(plan):
            if not isinstance(step, dict):
                continue
            if "description" not in step:
                continue
            validated.append({
                "step_number": step.get("step_number", i + 1),
                "description": step["description"],
                "tool": step.get("tool", None),
            })

        if not validated:
            raise ValueError("计划为空或所有步骤均缺少 description 字段")

        return validated

    def _generate_plan(self, question: str) -> list[dict]:
        """
        阶段一：生成执行计划。

        调用 LLM（不带 tools），让模型分析问题并输出 JSON 步骤列表。
        """
        prompt = self._build_planning_prompt(question)

        response = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": PLANNING_SYSTEM_PROMPT},
                {"role": "user", "content": prompt},
            ],
            temperature=0.3,
            response_format={"type": "json_object"},
        )

        raw_output = response.choices[0].message.content or ""
        _safe_print(f"[计划] LLM 原始输出:\n{raw_output}\n")

        plan = self._parse_plan_json(raw_output)
        plan = self._validate_plan(plan)
        return plan

    # ========== 阶段二：执行步骤 ==========

    def _build_execution_prompt(
        self, question: str, step: dict, previous_results: list[dict]
    ) -> str:
        """构建单个步骤执行时的用户消息"""
        parts = [f"原始问题：{question}"]
        parts.append(f"当前步骤（第 {step['step_number']} 步）：{step['description']}")

        if previous_results:
            context_lines = []
            for r in previous_results:
                context_lines.append(
                    f"第 {r['step_number']} 步（{r['description']}）的结果：{r['result']}"
                )
            parts.append("前面步骤的结果：\n" + "\n".join(context_lines))

        parts.append("请执行上述步骤，给出结果。")
        return "\n\n".join(parts)

    def _execute_single_step(
        self, question: str, step: dict, previous_results: list[dict]
    ) -> dict:
        """
        阶段二：执行单个步骤。

        使用 function calling 让 LLM 执行具体任务。每步最多 2 轮 LLM 调用：
        - 首轮：尝试调用工具完成任务
        - 次轮（如有工具调用）：消化工具返回结果
        - 若首轮即无工具调用，直接返回 LLM 的文本输出作为步骤结果

        Returns:
            dict: {"step_number": int, "description": str, "result": str}
        """
        tools = registry.get_tools_definitions()
        messages = [
            {"role": "system", "content": EXECUTION_SYSTEM_PROMPT},
            {"role": "user", "content": self._build_execution_prompt(question, step, previous_results)},
        ]

        # 每步最多 2 轮
        for sub_turn in range(2):
            response = self.client.chat.completions.create(
                model=self.model,
                messages=messages,
                tools=tools,
                temperature=0.3,
            )

            message = response.choices[0].message

            # 情况1：模型调用了工具
            if message.tool_calls:
                messages.append(message.model_dump(exclude_none=True))

                for tool_call in message.tool_calls:
                    tool_name = tool_call.function.name
                    tool_args = json.loads(tool_call.function.arguments)

                    _safe_print(f"  [执行] 第 {step['step_number']} 步调用工具: {tool_name}")
                    _safe_print(f"    参数: {json.dumps(tool_args, ensure_ascii=False)}")

                    result = registry.execute(tool_name, tool_args)
                    _safe_print(f"    结果: {result}")

                    messages.append({
                        "role": "tool",
                        "tool_call_id": tool_call.id,
                        "content": result,
                    })

                # 继续下一轮让 LLM 消化工具结果
                continue

            # 情况2：模型直接给出文本回复（无 tool_calls），执行完成
            result_text = message.content or ""
            _safe_print(f"  [完成] 第 {step['step_number']} 步结果: {result_text}")

            return {
                "step_number": step["step_number"],
                "description": step["description"],
                "result": result_text,
            }

        # 兜底：超过 2 轮仍未完成
        _safe_print(f"  [警告] 第 {step['step_number']} 步超过最大轮次，强制结束")
        return {
            "step_number": step["step_number"],
            "description": step["description"],
            "result": "该步骤超过最大执行轮次，未能完成",
        }

    # ========== 阶段三：修订计划（Replan） ==========

    def _build_replan_prompt(
        self,
        question: str,
        completed_steps: list[dict],
        remaining_plan: list[dict],
    ) -> str:
        """构建 replan 阶段的用户消息"""
        # 已完成步骤摘要
        completed_lines = []
        for r in completed_steps:
            completed_lines.append(
                f"第 {r['step_number']} 步（{r['description']}）\n  结果：{r['result']}"
            )
        completed_text = "\n".join(completed_lines) if completed_lines else "（无）"

        # 剩余计划
        if remaining_plan:
            remaining_lines = []
            for step in remaining_plan:
                tool_info = f" [工具: {step['tool']}]" if step.get("tool") else ""
                remaining_lines.append(f"  {step['step_number']}. {step['description']}{tool_info}")
            remaining_text = "\n".join(remaining_lines)
        else:
            remaining_text = "（无剩余步骤）"

        return f"""原始问题：{question}

已完成步骤及结果：
{completed_text}

当前剩余计划（尚未执行）：
{remaining_text}

请评估剩余计划是否合理。如果需要修订，输出修订后的剩余步骤（JSON 数组）；如果无需修订，原样输出剩余步骤；如果所有任务已完成，输出空数组 []。

仅输出 JSON 数组："""

    def _evaluate_and_replan(
        self,
        question: str,
        completed_steps: list[dict],
        remaining_plan: list[dict],
    ) -> list[dict]:
        """
        阶段三：评估已完成步骤的结果，决定是否修订剩余计划。

        将已完成步骤的结果和剩余计划一起发送给 LLM，
        让 LLM 判断剩余步骤是否仍然合理。若不合理，LLM 会输出修订后的计划。

        Args:
            question: 原始用户问题
            completed_steps: 已完成步骤列表
            remaining_plan: 尚未执行的剩余步骤

        Returns:
            list[dict]: 修订后的剩余步骤（可能与输入相同）
        """
        if not remaining_plan:
            return remaining_plan

        prompt = self._build_replan_prompt(question, completed_steps, remaining_plan)

        response = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": REPLAN_SYSTEM_PROMPT},
                {"role": "user", "content": prompt},
            ],
            temperature=0.3,
        )

        raw_output = response.choices[0].message.content or ""
        _safe_print(f"  [Replan] LLM 原始输出:\n  {raw_output}")

        try:
            new_remaining = self._parse_plan_json(raw_output)
            # 如果返回空数组，表示无需继续执行
            if not new_remaining:
                _safe_print("  [Replan] LLM 判断无需继续执行，提前结束")
                return []
            new_remaining = self._validate_plan(new_remaining)
            # 重新编号
            for i, step in enumerate(new_remaining, 1):
                step["step_number"] = i
            return new_remaining
        except ValueError:
            # 解析失败时保持原计划不变
            _safe_print("  [Replan] 解析失败，保持原计划不变")
            return remaining_plan

    # ========== 阶段四：综合答案 ==========

    def _build_synthesis_prompt(self, question: str, step_results: list[dict]) -> str:
        """构建综合阶段的用户消息"""
        lines = []
        for r in step_results:
            lines.append(
                f"第 {r['step_number']} 步（{r['description']}）：\n  结果：{r['result']}"
            )
        formatted_steps = "\n".join(lines)

        return f"""原始问题：{question}

执行过程与结果：
{formatted_steps}

请给出最终答案："""

    def _synthesize_answer(self, question: str, step_results: list[dict]) -> str:
        """
        阶段四：综合所有步骤结果，生成最终答案。

        调用 LLM（不带 tools），让模型汇总所有中间结果并输出流畅的最终回答。
        """
        prompt = self._build_synthesis_prompt(question, step_results)

        response = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": SYNTHESIS_SYSTEM_PROMPT},
                {"role": "user", "content": prompt},
            ],
            temperature=0.5,
        )

        return response.choices[0].message.content or ""

    # ========== 公开 API ==========

    def run(self, question: str, max_steps: int = 10) -> str:
        """
        完整的 Plan-Execute-Replan-Synthesize 流程。

        1. Plan: 生成初始计划
        2. 循环：执行步骤 → Replan（评估并修订剩余计划）→ 继续
        3. Synthesize: 综合最终答案

        Args:
            question: 用户问题
            max_steps: 最大执行步骤数

        Returns:
            str: 最终答案
        """
        # ---- 阶段一：制定初始计划 ----
        _safe_print("\n" + "=" * 50)
        _safe_print("  阶段一：制定计划 (Plan)")
        _safe_print("=" * 50)

        plan = self._generate_plan(question)

        if len(plan) > max_steps:
            _safe_print(f"[计划] 步骤数 ({len(plan)}) 超过上限 ({max_steps})，截断处理")
            plan = plan[:max_steps]

        _safe_print(f"\n[计划] 共 {len(plan)} 个步骤:")
        for step in plan:
            tool_info = f" [工具: {step['tool']}]" if step["tool"] else " [无工具]"
            _safe_print(f"  {step['step_number']}. {step['description']}{tool_info}")

        # ---- 阶段二 & 三：执行 + Replan 循环 ----
        _safe_print("\n" + "=" * 50)
        _safe_print("  阶段二 & 三：执行 + Replan 循环")
        _safe_print("=" * 50)

        completed_steps: list[dict] = []
        replan_count = 0

        while plan:
            # 取当前计划的第一步执行
            step = plan.pop(0)
            # 重新编号（因为 replan 可能改变了计划结构）
            step["step_number"] = len(completed_steps) + 1

            _safe_print(f"\n--- 执行第 {step['step_number']} 步 ---")
            result = self._execute_single_step(question, step, completed_steps)
            completed_steps.append(result)

            # 检查是否超过最大步骤数
            if len(completed_steps) >= max_steps:
                _safe_print(f"\n[Replan] 已达到最大步骤数 ({max_steps})，停止执行")
                break

            # 如果还有剩余步骤，进入 Replan 阶段
            if plan:
                _safe_print(f"\n  --- Replan 评估（第 {replan_count + 1} 次）---")
                _safe_print(f"  已完成 {len(completed_steps)} 步，剩余 {len(plan)} 步")
                _safe_print(f"  剩余步骤: {[s['description'] for s in plan]}")

                new_remaining = self._evaluate_and_replan(question, completed_steps, plan)

                if new_remaining != plan:
                    replan_count += 1
                    _safe_print(f"  [Replan] 计划已修订！新剩余步骤:")
                    for s in new_remaining:
                        tool_info = f" [工具: {s['tool']}]" if s.get("tool") else " [无工具]"
                        _safe_print(f"    {s['step_number']}. {s['description']}{tool_info}")
                    plan = new_remaining
                else:
                    _safe_print("  [Replan] 计划无需修订，继续执行")

                # 截断检查
                total = len(completed_steps) + len(plan)
                if total > max_steps:
                    plan = plan[:max_steps - len(completed_steps)]

        _safe_print(f"\n[执行完成] 共执行 {len(completed_steps)} 步，触发 {replan_count} 次 replan")

        # ---- 阶段四：综合答案 ----
        _safe_print("\n" + "=" * 50)
        _safe_print("  阶段四：综合答案 (Synthesize)")
        _safe_print("=" * 50)

        final_answer = self._synthesize_answer(question, completed_steps)

        _safe_print(f"\n[最终答案]\n{final_answer}")
        return final_answer

    def run_stream(self, question: str, max_steps: int = 10):
        """
        流式版本的 Plan-Execute-Replan-Synthesize 流程（生成器）。

        逐步 yield 状态字典，便于前端展示进度。

        Yields:
            dict: 状态信息
                {"type": "phase", "phase": "planning"}
                {"type": "plan", "steps": [...]}
                {"type": "phase", "phase": "executing"}
                {"type": "step_start", "number": int, "description": str}
                {"type": "step_tool_call", "name": str, "args": dict, "result": str}
                {"type": "step_result", "number": int, "result": str}
                {"type": "replan", "old_remaining": [...], "new_remaining": [...]}
                {"type": "phase", "phase": "synthesizing"}
                {"type": "answer", "content": str}
        """
        # ---- 阶段一：制定计划 ----
        yield {"type": "phase", "phase": "planning"}

        plan = self._generate_plan(question)
        if len(plan) > max_steps:
            plan = plan[:max_steps]

        yield {"type": "plan", "steps": list(plan)}  # 拷贝一份，避免后续 pop 修改影响已 yield 的数据

        # ---- 阶段二 & 三：执行 + Replan 循环 ----
        yield {"type": "phase", "phase": "executing"}

        completed_steps: list[dict] = []
        tools = registry.get_tools_definitions()

        while plan:
            step = plan.pop(0)
            step["step_number"] = len(completed_steps) + 1

            yield {
                "type": "step_start",
                "number": step["step_number"],
                "description": step["description"],
            }

            # 执行单步骤
            messages = [
                {"role": "system", "content": EXECUTION_SYSTEM_PROMPT},
                {"role": "user", "content": self._build_execution_prompt(question, step, completed_steps)},
            ]

            step_done = False
            for sub_turn in range(2):
                response = self.client.chat.completions.create(
                    model=self.model,
                    messages=messages,
                    tools=tools,
                    temperature=0.3,
                )

                message = response.choices[0].message

                if message.tool_calls:
                    messages.append(message.model_dump(exclude_none=True))

                    for tool_call in message.tool_calls:
                        tool_name = tool_call.function.name
                        tool_args = json.loads(tool_call.function.arguments)
                        result = registry.execute(tool_name, tool_args)

                        yield {
                            "type": "step_tool_call",
                            "name": tool_name,
                            "args": tool_args,
                            "result": result,
                        }

                        messages.append({
                            "role": "tool",
                            "tool_call_id": tool_call.id,
                            "content": result,
                        })
                    continue

                # 无 tool_calls，执行完成
                result_text = message.content or ""
                completed_steps.append({
                    "step_number": step["step_number"],
                    "description": step["description"],
                    "result": result_text,
                })

                yield {
                    "type": "step_result",
                    "number": step["step_number"],
                    "result": result_text,
                }
                step_done = True
                break

            if not step_done:
                completed_steps.append({
                    "step_number": step["step_number"],
                    "description": step["description"],
                    "result": "执行超时",
                })
                yield {
                    "type": "step_result",
                    "number": step["step_number"],
                    "result": "执行超时",
                }

            # 检查步骤上限
            if len(completed_steps) >= max_steps:
                break

            # Replan
            if plan:
                new_remaining = self._evaluate_and_replan(question, completed_steps, plan)
                if new_remaining != plan:
                    yield {
                        "type": "replan",
                        "old_remaining": [s["description"] for s in plan],
                        "new_remaining": [s["description"] for s in new_remaining],
                    }
                    plan = new_remaining

                total = len(completed_steps) + len(plan)
                if total > max_steps:
                    plan = plan[:max_steps - len(completed_steps)]

        # ---- 阶段四：综合答案 ----
        yield {"type": "phase", "phase": "synthesizing"}

        final_answer = self._synthesize_answer(question, completed_steps)
        yield {"type": "answer", "content": final_answer}


# ==================== Demo ====================

if __name__ == "__main__":
    agent = PlanExecuteAgent()
    question = (
        "请帮我完成以下任务："
        "1. 计算 (123 + 234) * 5 的值；"
        "2. 统计单词 'dwajiogwamdwao' 有多少个字母；"
        "3. 告诉我现在几点。"
        "4. 告诉我北京今天天气如何。"
        "最后用中文总结所有结果。"
    )
    agent.run(question)
