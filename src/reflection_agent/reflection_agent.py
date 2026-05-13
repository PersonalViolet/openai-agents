"""
Reflection agent: Generate → Critique → Revise loop.
Works for any generation task (writing, code, analysis).
"""
from openai import OpenAI
from dotenv import load_dotenv
import os
 
load_dotenv()
 
 
class ReflectAgent:
    def __init__(
            self,
            model: str = "deepseek-v4-flash",
            api_key: str | None = None,
            base_url: str = "https://api.deepseek.com"):
        api_key = api_key or os.getenv("DEEPSEEK_API_KEY")
        if not api_key:
            raise ValueError("未设置 DEEPSEEK_API_KEY 环境变量")
        self.client = OpenAI(api_key=api_key, base_url=base_url)
        self.model = model

    def generate(self, task: str, previous_attempt: str = "", feedback: str = "") -> str:
        """根据任务和反馈生成或修订内容。"""
        messages = [
            {
                "role": "system",
                "content": (
                    "你是一位专业作家。生成高质量的内容。"
                    "如果收到对之前版本的反馈，请据此进行修订。"
                )
            }
        ]
        
        if previous_attempt and feedback:
            messages.append({
                "role": "user",
                "content": (
                    f"任务：{task}\n\n"
                    f"之前的版本：\n{previous_attempt}\n\n"
                    f"反馈：\n{feedback}\n\n"
                    f"请根据反馈进行修订。"
                )
            })
        else:
            messages.append({"role": "user", "content": f"任务：{task}"})
        
        response = self.client.chat.completions.create(
            model=self.model, messages=messages, temperature=0.7
        )
        return response.choices[0].message.content
 
 
    def critique(self, task: str, content: str) -> dict:
        """评估生成的内容。返回反馈和质量评分。"""
        response = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "你是一位严格的评审员。根据任务评估内容质量。"
                        "提供具体、可操作的反馈意见。按1-10分评定质量等级。"
                        "输出JSON格式：{\"score\": N, \"feedback\": \"...\", \"issues\": [\"...\"]}"
                    )
                },
                {
                    "role": "user",
                    "content": f"任务：{task}\n\n待评审内容：\n{content}"
                }
            ],
            response_format={"type": "json_object"},
            temperature=0.3,  # 降低温度以获得更稳定的评审结果
        )
        import json
        return json.loads(response.choices[0].message.content)
 
 
    def reflect(self, task: str, max_iterations: int = 3, quality_threshold: int = 8) -> str:
        """完整的反思循环：生成 → 评审 → 修订。"""
        print(f"📝 任务：{task}\n")
        
        # 初始生成
        content = self.generate(task)
        print(f"草稿 1:\n{content[:200]}...\n")
        
        for i in range(max_iterations):
            # 评审
            review = self.critique(task, content)
            score = review.get("score", 0)
            feedback = review.get("feedback", "")
            issues = review.get("issues", [])
            
            print(f"评审 {i+1}: 得分 {score}/10")
            print(f"  问题：{issues}")
            
            # 检查是否达到质量标准
            if score >= quality_threshold:
                print(f"✅ 已达到质量标准 ({score} >= {quality_threshold})")
                return content
            
            # 修订
            content = self.generate(task, content, feedback)
            print(f"\n草稿 {i+2}:\n{content[:200]}...\n")
        
        print(f"⚠ 已达最大迭代次数，返回最佳结果")
        return content
 
 
# ── 使用示例 ─────────────────────────────────────────────

if __name__ == "__main__":
    reflection_agent = ReflectAgent()
    result = reflection_agent.reflect(
                task="用简洁的语言解释神经网络如何学习，" \
                "适合没有机器学习背景的开发者阅读。" \
                "包含一个简单的类比和代码示例。",
                max_iterations=3,
                quality_threshold=8
)
    print(f"\n{'='*60}\n最终输出：\n{result}")