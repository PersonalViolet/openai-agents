from src.simple_QAagent import SimpleQAAgent

def test_simple_qa_agent():
    print("Testing Simple QA Agent")

    agent = SimpleQAAgent()

    # 测试问答
    questions = [
        "你好，请介绍一下自己",
        "Python是什么？",
        "机器学习和人工智能有什么区别？"
    ]

    for question in questions:
        print(f"Question: {question}")
        answer = agent.ask(question)
        print(f"Answer: {answer}")

    # 测试对话连贯
    q1 = "我最喜欢的角色是卡提西亚"
    a1 = agent.ask(q1)
    print(f"Question: {q1}")
    print(f"Answer: {a1}")

    # 第二轮
    q2 = "我刚刚说我喜欢什么角色？"
    a2 = agent.ask(q2)
    print(f"Question: {q2}")
    print(f"Answer: {a2}")

    print("Testing Simple QA Agent Done")

if __name__ == "__main__":
    test_simple_qa_agent()