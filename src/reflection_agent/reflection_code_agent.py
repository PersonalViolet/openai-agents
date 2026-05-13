"""
Code reflection agent: Generate → Test → Fix loop.
"""
import openai
import subprocess
import tempfile
import os
from dotenv import load_dotenv

load_dotenv()

class ReflectionCodeAgent:
    def __init__(self, model: str = "deepseek-v4-flash", 
                 api_key: str | None = None, 
                 base_url: str = "https://api.deepseek.com"):
        api_key = api_key or os.getenv("DEEPSEEK_API_KEY")
        if not api_key:
            raise ValueError("未设置 DEEPSEEK_API_KEY 环境变量")
        self.client = openai.OpenAI(api_key=api_key, base_url=base_url)
        self.model = model

    def _generate_code(self, task: str, previous_attempt: str = "", error: str = ""):
        system_prompt = (
            "你是一个专业的 Python 程序员。根据任务描述生成高质量的代码。"
            "如果收到之前版本的代码和错误信息，请据此进行修订。"
            "你只能输出python代码，不要输出markdown格式。"
        )
        messages = [
            {"role": "system", "content": system_prompt}
        ]
        if previous_attempt and error:
            user_prompt = (
                f"任务：{task}\n\n"
                f"之前的代码： {previous_attempt}\n\n"
                f"错误信息：{error}\n\n"
                "请基于之前的代码和错误信息进行修正。"
            )
            messages.append({"role": "user", "content": user_prompt})
        else:
            messages.append({"role": "user", "content": f"任务：{task}"})
        response = self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            temperature=0.2,  # 降低温度以获得更稳定的代码输出
        )
        code = response.choices[0].message.content
        if code.startswith("```"):
            code = "\n".join(code.split("\n")[1:-1])
        return code
    
    def _test_code(self, code: str) -> dict:
        """测试代码，返回执行结果或错误信息。"""
        with tempfile.NamedTemporaryFile(mode="w", suffix=".py", delete=False) as f:
            f.write(code)
            f.flush()
            
            try:
                result = subprocess.run(
                    ["python", f.name],
                    capture_output=True, text=True, timeout=10, encoding="utf-8"
                )
                
                if result.returncode == 0:
                    return {
                        "success": True,
                        "output": result.stdout[:500],
                    }
                else:
                    return {
                        "success": False,
                        "error": result.stderr[:500],
                    }
            except subprocess.TimeoutExpired:
                os.unlink(f.name)
                return {"success": False, "error": "Code execution timed out (10s)"}
            finally:
                try:
                    os.unlink(f.name)
                except PermissionError:
                    pass
            
    def run(self, task: str, max_iterations: int = 3) -> str:
        code = self._generate_code(task)
        for i in range(max_iterations):
            print(f"📝 测试生成的代码（第 {i+1} 轮）")
            result = self._test_code(code)
            if result["success"]:
                print(f"✅ 代码成功运行，返回结果：\n{result['output']}")
                return code
            print(f"\n❌ 测试失败，返回错误信息：\n{result['error']}\n")
            code = self._generate_code(task, code, result["error"])
        print("⚠️ 达到最大迭代次数，未能生成正确的代码。")
        return code
    
if __name__ == "__main__":
    agent = ReflectionCodeAgent()
    print(agent.run("编写一个python 函数，实现快速排序算法,对随机生成的50个整数进行排序,并输出排序前后的对比结果"))




