# react_engine.py
import re
from llm_client import LLMClient
from tool_registry import registry

# 这是一个极其强大的 Prompt，就是它教会了 AI 怎么思考
REACT_PROMPT = """
你是一个有能力的 AI 助手。你可以使用以下工具来回答问题：

{tool_desc}

请务必严格遵循以下格式进行回复（不要偏离）：

Question: 用户的问题
Thought: 我应该通过什么步骤来解决这个问题？
Action: 工具名称
Action Input: 工具参数（必须是标准的 JSON 格式，如 {{"key": "value"}}）
Observation: 工具返回的结果（这一步由程序填写，你不要自己编）
... (重复 Thought/Action/Observation 直到得到答案)
Thought: 我已经得到答案了
Finish: 最终给用户的回答

现在，开始！

Question: {question}
"""

class ReActAgent:
    def __init__(self, llm: LLMClient):
        self.llm = llm
    
    def run(self, question):
        # 1. 填入工具描述
        tool_desc = registry.get_tools_desc()
        prompt = REACT_PROMPT.format(tool_desc=tool_desc, question=question)
        
        # 2. 开始循环思考（防止死循环，最多跑 5 轮）
        for i in range(5):
            print(f"\n--- 第 {i+1} 轮思考 ---")
            
            # 让 AI 思考
            response = self.llm.chat(prompt)
            print(f"[AI 回复]:\n{response}")
            
            # 把 AI 的回复拼接到 Prompt 后面，形成记忆链
            prompt += response + "\n"
            
            # 3. 检查 AI 是否想结束了
            if "Finish:" in response:
                return response.split("Finish:")[-1].strip()
            
            # 4. 解析 Action（用正则抓取 AI 想调用的工具）
            action_match = re.search(r"Action:\s*(.*)", response)
            input_match = re.search(r"Action Input:\s*(.*)", response)
            
            if action_match and input_match:
                tool_name = action_match.group(1).strip()
                tool_args = input_match.group(1).strip()
                
                print(f"[调用] 捕获行动: 调用 {tool_name} 参数 {tool_args}")

                # 5. 真正执行 Python 函数
                tool_result = registry.execute(tool_name, tool_args)
                print(f"[结果] 执行结果: {tool_result}")
                
                # 6. 把结果作为 'Observation' 喂回给 AI
                observation = f"Observation: {tool_result}\n"
                prompt += observation
            else:
                # AI 没按套路出牌，或者正在思考中，没调用工具
                pass

        return "思考超时，任务失败"
    
if __name__ == "__main__":
    llm = LLMClient()
    agent = ReActAgent(llm)
    print(agent.run("当前时间是多少？"))