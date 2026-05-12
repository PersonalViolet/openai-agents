import os
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()

class SimpleQAAgent:
    def __init__(self, model: str = "deepseek-v4-flash"):
        api_key = os.getenv("DEEPSEEK_API_KEY")
        base_url = "https://api.deepseek.com"
        if not api_key:
            raise ValueError("DEEPSEEK_API_KEY not set")
        self.client = OpenAI(
            api_key = api_key,
            base_url = base_url
        )
        self.model = model
        self.conversation_history: list[dict[str, str]] = []
        self.system_prompt = "你是一个AI助手，请回答问题。"
        
    def add_to_history(self, role: str, content: str):
        self.conversation_history.append({
            "role": role, 
            "content": content})
        
        if len(self.conversation_history) > 10:
            self.conversation_history = self.conversation_history[-10:]
    
    def chat(self, question: str) -> str:
        self.add_to_history("user", question)
        messages = [
            {"role": "system", "content": self.system_prompt}
        ]
        messages.extend(self.conversation_history)

        try:
            response = self.client.chat.completions.create(
                model = self.model,
                messages = messages,
                temperature = 0.9,
                max_tokens = 500
            )

            answer = response.choices[0].message.content
            self.add_to_history("assistant", answer)
            return answer
        except Exception as e:
            error_msg = f"调用API时发生错误: {str(e)}"
            print(error_msg)
            return error_msg
        
    def clear_history(self):
        self.conversation_history.clear()

if __name__ == "__main__":
    agent = SimpleQAAgent()
    while True:
        question = input("请输入问题：")
        if question.lower() == "exit":
            break
        answer = agent.chat(question)
        print(answer)
        