"""
=============================================================
Agent 教程（LangChain 框架版）
=============================================================

对比 learn_agent.py（手写版），这里用 LangChain 的 create_agent 实现同样功能。
你会发现框架帮你封装了整个 Agent 循环，代码更简洁，但内部原理是一样的。

学习建议：
1. 先看 learn_agent.py 理解原理
2. 再看这个文件理解框架如何简化代码
3. 实际项目中用框架版（更稳定、功能更多）

运行方式：
    export GITHUB_TOKEN=ghp_你的token
    python learn_agent_langchain.py
=============================================================
"""

from langchain.agents import create_agent


# ============================================================
# 定义工具 —— 和手写版完全一样的函数
# 区别：create_agent 会自动读取函数名、docstring、类型注解来生成工具描述
# 所以 docstring 写清楚很重要！
# ============================================================


def get_weather(city: str) -> str:
    """查询指定城市的天气信息。参数 city: 城市名称，如北京、上海。"""
    weather_data = {"北京": "晴天，25°C", "上海": "多云，22°C", "深圳": "小雨，28°C"}
    return weather_data.get(city, f"{city}：数据暂无")


def calculate(expression: str) -> str:
    """计算数学表达式。参数 expression: 数学表达式，如 2+3*4。"""
    try:
        return f"{expression} = {eval(expression)}"
    except Exception as e:
        return f"计算错误：{e}"


def search_knowledge(query: str) -> str:
    """搜索知识库，可查找退货政策、营业时间、联系方式等信息。参数 query: 搜索关键词。"""
    knowledge = {
        "退货政策": "7天无理由退货，商品需保持原包装完好。",
        "营业时间": "周一至周五 9:00-18:00，周末 10:00-16:00。",
        "联系方式": "客服电话：400-123-4567",
    }
    for key, value in knowledge.items():
        if key in query:
            return value
    return "未找到相关信息。"


# ============================================================
# 创建 Agent —— 一行代码搞定！
#
# create_agent 内部自动完成了：
# 1. 把函数转换为工具描述（读取 docstring + 类型注解）
# 2. 构建 Agent 循环（就是 learn_agent.py 里手写的 while 循环）
# 3. 管理对话历史
# ============================================================

agent = create_agent(
    model="openai:gpt-4.1-mini",  # 模型格式："provider:model_name"
    tools=[get_weather, calculate, search_knowledge],  # 直接传函数列表
    system_prompt="你是一个智能客服助手，请用中文回答。",
)

# ============================================================
# 运行 Agent —— invoke 一调就完事
#
# 对比手写版：
#   手写版：你自己写 while 循环、判断 tool_calls、执行工具、拼接消息...
#   框架版：invoke() 内部帮你做了所有这些事
# ============================================================

if __name__ == "__main__":
    questions = [
        "北京今天天气怎么样？",
        "帮我算一下 (15 + 27) * 3",
        "你们的退货政策是什么？",
        "你好，请问你是谁？",
    ]

    for q in questions:
        print(f"\n{'='*50}")
        print(f"用户：{q}")
        # invoke 就是手写版里整个 while 循环的封装
        result = agent.invoke({"messages": [{"role": "user", "content": q}]})
        # result 包含完整的消息历史，最后一条是 Agent 的回答
        final_message = result["messages"][-1]
        print(f"Agent：{final_message.content}")
