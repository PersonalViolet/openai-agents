# Plan-and-Execute Agent 教程（含 Replan）

## 什么是 Plan-and-Execute 模式？

Plan-and-Execute（计划-执行）是一种 Agent 架构模式，将问题解决过程分为四个阶段：

1. **Plan（计划）**：LLM 分析用户问题，一次性生成完整的步骤列表（JSON 格式）
2. **Execute（执行）**：按顺序执行当前步骤，使用 function calling 调用工具
3. **Replan（修订计划）**：每步执行后，LLM 评估已完成步骤的结果，判断剩余计划是否需要修订
4. **Synthesize（综合）**：汇总所有步骤结果，生成流畅的最终答案

与简单的 Plan-then-Execute 不同，**Replan** 是这个实现的核心亮点——Agent 不是盲目执行初始计划，而是在每步后重新评估，就像人类在执行复杂任务时会根据中间结果调整后续步骤一样。

### 与 ReAct 模式的对比

| 对比维度 | ReAct | Plan-and-Execute（无 Replan） | Plan-and-Execute（含 Replan） |
|---|---|---|---|
| 决策时机 | 每步决策，边想边做 | 一次性规划，然后执行 | 先规划，执行中根据反馈修订 |
| 思考与行动 | 交错进行 | 完全分离 | 分离但支持动态修订 |
| 适应性 | 高（每步重新判断） | 低（固守初始计划） | 高（根据结果调整计划） |
| 可预测性 | 低 | 高 | 中（计划可见但可能变化） |
| 适用场景 | 探索性任务、对话式交互 | 步骤完全确定的简单任务 | 有依赖关系的多步骤复杂任务 |

### 为什么需要 Replan？

考虑这个场景：用户问"计算 15 * 20 的结果，然后计算 100 - 这个结果"。

- 初始计划：第1步计算 15*20，第2步计算 100 - 第1步结果
- 第1步执行结果：300
- **Replan 评估**：第2步变成 100 - 300 = -200，结果可能是负数，需要确认这是用户想要的

如果没有 Replan，Agent 会机械执行第2步。有了 Replan，Agent 可以在发现中间结果（300 大于 100）时调整后续步骤的描述或增加说明步骤。

---

## 工作流程

### 阶段一：制定计划（Plan）

Agent 将可用工具列表以文本形式告诉 LLM，让 LLM 分析用户问题并输出 JSON 格式的步骤列表。

**为什么不用 function calling？** 计划阶段的目标是"思考"而非"执行"。用纯文本让 LLM 输出 JSON，可以更好地控制输出格式。

**计划 JSON 格式：**

```json
[
  {"step_number": 1, "description": "计算 15*20 的结果", "tool": "calculator"},
  {"step_number": 2, "description": "计算 100 减去上一步的结果", "tool": "calculator"},
  {"step_number": 3, "description": "统计单词字母数", "tool": "get_length"},
  {"step_number": 4, "description": "用中文总结所有结果", "tool": null}
]
```

### 阶段二：逐步执行（Execute）

按照计划顺序执行当前步骤。每步最多 2 轮 LLM 调用（首轮调用工具 + 次轮消化结果）。前序步骤的结果作为上下文传递给当前步骤。

### 阶段三：修订计划（Replan）★核心创新

**这是本实现区别于简单 Plan-then-Execute 的关键。**

每步执行完成后，如果还有剩余步骤，Agent 会进入 Replan 阶段：

1. 将**已完成的步骤及结果**和**剩余步骤计划**一起发送给 LLM
2. LLM 评估剩余计划是否仍然合理
3. LLM 可能做出的决策：
   - **保持原计划**：剩余步骤仍然合理，无需修改
   - **修订计划**：根据新信息调整后续步骤（修改描述、重排顺序、增删步骤）
   - **提前结束**：返回空数组 `[]`，表示所有任务已完成

**Replan 的触发条件**：只要还有剩余步骤就会触发。对于只有 1 个步骤的简单问题，Replan 不会触发（因为没有剩余步骤需要评估）。

### 阶段四：综合答案（Synthesize）

所有步骤执行完毕后，LLM 收到原始问题和所有步骤的结果，将它们整合为一段流畅完整的中文回答。

---

## 代码结构

```
src/plan_execute_agent/
    __init__.py               # 导出 PlanExecuteAgent、ToolRegistry、registry
    plan_execute_agent.py     # 核心 Agent 类（含四阶段流程）
    tool_registry.py          # 工具注册中心
    plan_execute_agent.md     # 本文档
```

### plan_execute_agent.py — 核心类

**`PlanExecuteAgent`** 是主要的 Agent 类。

关键方法：

| 方法 | 所属阶段 | 说明 |
|---|---|---|
| `_generate_plan(question)` | Plan | 调用 LLM 生成 JSON 计划 |
| `_execute_single_step(question, step, prev_results)` | Execute | 执行单个步骤（function calling） |
| `_evaluate_and_replan(question, completed, remaining)` | **Replan** | 评估是否需要修订剩余计划 |
| `_synthesize_answer(question, step_results)` | Synthesize | 综合最终答案 |
| `run(question, max_steps)` | 全部 | 完整四阶段流程，返回最终答案 |
| `run_stream(question, max_steps)` | 全部 | 生成器版本，逐步 yield 状态事件 |

**四个 System Prompt**（模块级常量）：

- `PLANNING_SYSTEM_PROMPT`：教导 LLM 扮演"规划者"
- `EXECUTION_SYSTEM_PROMPT`：教导 LLM 扮演"执行者"
- `REPLAN_SYSTEM_PROMPT`：教导 LLM 扮演"计划修订者"★
- `SYNTHESIS_SYSTEM_PROMPT`：教导 LLM 扮演"综合者"

### tool_registry.py — 工具注册中心

- `ToolRegistry` 类：管理工具的注册（装饰器模式）、定义生成（OpenAI function calling JSON Schema）、文本描述生成、执行
- `get_tools_descriptions()`：返回人类可读的工具列表文本，供 Plan 和 Replan 阶段使用
- 内置三个工具：`calculator`、`get_length`、`get_time`

---

## 运行示例

### 基本用法

```python
from src.plan_execute_agent import PlanExecuteAgent

agent = PlanExecuteAgent()
answer = agent.run("计算 (123 + 234) * 5 的值，单词 HelloWorld 有几个字母，以及现在几点？")
print(answer)
```

### 触发 Replan 的示例

对于复杂问题，Agent 在每步执行后会进入 Replan 阶段。控制台输出示例：

```
==================================================
  阶段一：制定计划 (Plan)
==================================================
[计划] 共 4 个步骤:
  1. 计算 (123 + 234) * 5 的值 [工具: calculator]
  2. 统计单词字母数 [工具: get_length]
  3. 获取当前时间 [工具: get_time]
  4. 用中文总结 [无工具]

==================================================
  阶段二 & 三：执行 + Replan 循环
==================================================

--- 执行第 1 步 ---
  [执行] 第 1 步调用工具: calculator  参数: {"expression": "(123 + 234) * 5"}
  [完成] 第 1 步结果: 结果是 1785

  --- Replan 评估（第 1 次）---
  已完成 1 步，剩余 3 步
  [Replan] 计划无需修订，继续执行

--- 执行第 2 步 ---
  [执行] 第 2 步调用工具: get_length  参数: {"text": "HelloWorld"}
  [完成] 第 2 步结果: 10 个字母

  --- Replan 评估（第 2 次）---
  [Replan] 计划无需修订，继续执行
...
```

### 流式输出

```python
for event in agent.run_stream("计算 1+1"):
    print(event)
```

新增的 Replan 事件：
- `{"type": "replan", "old_remaining": [...], "new_remaining": [...]}` — 计划被修订

---

## 扩展指南

### 自定义 Replan 策略

你可以修改 `REPLAN_SYSTEM_PROMPT` 来调整 Replan 行为：

- **激进模式**：让 LLM 更积极地修订计划（降低修订门槛）
- **保守模式**：只在结果明显异常时才修订（提高修订门槛）
- **始终修订**：每步后强制重新生成剩余计划

### 添加新工具

在 `tool_registry.py` 中使用 `@registry.register()` 装饰器：

```python
@registry.register(
    name="web_search",
    description="搜索互联网获取信息",
    parameters={
        "type": "object",
        "properties": {
            "query": {"type": "string", "description": "搜索关键词"}
        },
        "required": ["query"],
    },
)
def web_search(query: str) -> str:
    return f"关于 '{query}' 的搜索结果..."
```
