# tool_registry.py
import json
from datetime import datetime
class ToolRegistry:
    def __init__(self):
        self.tools = {}

    def register(self, name, description):
        """这是一个装饰器，用来把函数注册进工具箱"""
        def decorator(func):
            self.tools[name] = {
                "func": func,
                "desc": description
            }
            return func
        return decorator

    def get_tools_desc(self):
        """生成一段话，告诉 AI 有哪些工具"""
        desc_list = []
        for name, info in self.tools.items():
            desc_list.append(f"- {name}: {info['desc']}")
        return "\n".join(desc_list)
    
    def execute(self, tool_name, tool_args_json):
        """执行工具的核心逻辑"""
        if tool_name not in self.tools:
            return f"Error: 工具 {tool_name} 不存在"
        
        try:
            # AI 可能会给参数加个列表框，做简单的清洗
            # 例如: {"a": 1} 才是对的
            args = json.loads(tool_args_json)
            
            func = self.tools[tool_name]["func"]
            return func(**args)
        except Exception as e:
            return f"Error: 工具执行失败 - {str(e)}"

# 创建全局工具箱
registry = ToolRegistry()

# === 定义我们的工具 ===

@registry.register(name="calculator", description="计算器工具。输入参数: {'expression': '数学表达式'}")
def calculator(expression):
    try:
        # 这是一个危险的函数，仅做演示！生产环境请用 safer_eval
        return eval(expression)
    except:
        return "计算出错"

@registry.register(name="get_length", description="测量字符串长度。输入参数: {'text': '字符串'}")
def get_length(text):
    return len(text)

@registry.register(name="get_time", description="获取当前时间，输入参数: {}")
def get_time():
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")