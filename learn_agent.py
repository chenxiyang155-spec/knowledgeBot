"""
=============================================================
Agent 入门教程 - 从零理解 AI Agent 的工作原理
=============================================================

什么是 Agent？
- Agent = LLM（大语言模型） + Tools（工具） + 决策循环
- LLM 负责"思考"，Tools 负责"行动"，Agent 把两者串起来

核心概念（ReAct 模式）：
1. Reasoning（推理）：LLM 分析用户问题，决定下一步做什么
2. Action（行动）：调用合适的工具获取信息或执行操作
3. Observation（观察）：拿到工具返回的结果
4. 重复 1-3 直到能给出最终答案

本文件提供两种实现方式：
- 手写版（已注释）：展示 Agent 内部原理
- LangChain 版（当前生效）：用框架简化代码

运行方式：
    export GITHUB_TOKEN=ghp_你的token
    python learn_agent.py
=============================================================
"""

# import os
# import json
# from dotenv import load_dotenv
# from openai import OpenAI
from langchain.agents import create_agent

# ============================================================
# 第一步：加载环境变量，初始化 LLM 客户端
# ============================================================

# --- 手写版：需要手动初始化客户端 ---
# load_dotenv()
#
# client = OpenAI(
#     api_key=os.getenv("GITHUB_TOKEN"),
#     base_url="https://models.github.ai/inference/v1",
# )
#
# MODEL = "gpt-4.1-mini"  # GitHub Models 提供的免费模型

# --- LangChain 版：create_agent 内部自动处理客户端初始化 ---
# 只需指定 "provider:model" 格式即可


# ============================================================
# 第二步：定义工具（Tools）
#
# 两种方式的工具函数完全一样！
# 区别：手写版需要额外写 TOOLS 描述（第三步），
#       LangChain 版自动从函数签名 + docstring 生成描述。
# ============================================================


def get_weather(city: str) -> str:
    """查询指定城市的天气信息。参数 city: 城市名称，如北京、上海。"""
    weather_data = {
        "北京": "晴天，25°C",
        "上海": "多云，22°C",
        "深圳": "小雨，28°C",
    }
    return weather_data.get(city, f"{city}：数据暂无，请稍后再试")


def calculate(expression: str) -> str:
    """计算数学表达式，支持加减乘除。参数 expression: 数学表达式，如 2+3*4。"""
    try:
        result = eval(expression)
        return f"{expression} = {result}"
    except Exception as e:
        return f"计算错误：{e}"


def search_knowledge(query: str) -> str:
    """搜索知识库，查找退货政策、营业时间、联系方式等信息。参数 query: 搜索关键词。"""
    knowledge = {
        "退货政策": "7天无理由退货，商品需保持原包装完好。",
        "营业时间": "周一至周五 9:00-18:00，周末 10:00-16:00。",
        "联系方式": "客服电话：400-123-4567，邮箱：support@example.com",
    }
    for key, value in knowledge.items():
        if key in query:
            return value
    return "未找到相关信息，建议联系人工客服。"


# ============================================================
# 第三步：定义工具的描述（OpenAI Function Calling 格式）
#
# --- 手写版才需要这一步 ---
# LangChain 版会自动从函数的类型注解和 docstring 生成这些描述，
# 所以第二步的 docstring 写清楚很重要！
# ============================================================

# TOOLS = [
#     {
#         "type": "function",
#         "function": {
#             "name": "get_weather",
#             "description": "查询指定城市的天气信息",
#             "parameters": {
#                 "type": "object",
#                 "properties": {
#                     "city": {"type": "string", "description": "城市名称，如：北京、上海"}
#                 },
#                 "required": ["city"],
#             },
#         },
#     },
#     {
#         "type": "function",
#         "function": {
#             "name": "calculate",
#             "description": "计算数学表达式，支持加减乘除",
#             "parameters": {
#                 "type": "object",
#                 "properties": {
#                     "expression": {"type": "string", "description": "数学表达式，如：2+3*4"}
#                 },
#                 "required": ["expression"],
#             },
#         },
#     },
#     {
#         "type": "function",
#         "function": {
#             "name": "search_knowledge",
#             "description": "搜索知识库，查找退货政策、营业时间、联系方式等信息",
#             "parameters": {
#                 "type": "object",
#                 "properties": {
#                     "query": {"type": "string", "description": "搜索关键词"}
#                 },
#                 "required": ["query"],
#             },
#         },
#     },
# ]
#
# # 工具名称 → 函数的映射，方便后续调用
# TOOL_MAP = {
#     "get_weather": get_weather,
#     "calculate": calculate,
#     "search_knowledge": search_knowledge,
# }


# ============================================================
# 第四步：实现 Agent
#
# --- 手写版：自己实现核心循环 ---
# --- LangChain 版：一行 create_agent 搞定 ---
# ============================================================

# --- 手写版 Agent 循环（已注释） ---
# def run_agent(user_input: str) -> str:
#     """
#     Agent 主函数：接收用户输入，返回最终回答。
#
#     内部流程：
#     用户提问 → LLM思考 → [需要工具?] → 调用工具 → LLM再思考 → 最终回答
#     """
#     print(f"\n{'='*50}")
#     print(f"用户提问：{user_input}")
#     print(f"{'='*50}")
#
#     # 初始化对话历史
#     messages = [
#         {
#             "role": "system",
#             "content": (
#                 "你是一个智能客服助手。你可以使用工具来查询天气、计算数学题、搜索知识库。"
#                 "请根据用户的问题，决定是否需要使用工具。如果不需要工具，直接回答即可。"
#                 "请用中文回答。"
#             ),
#         },
#         {"role": "user", "content": user_input},
#     ]
#
#     # Agent 循环（最多 5 轮，防止无限循环）
#     max_iterations = 5
#     for i in range(max_iterations):
#         print(f"\n--- Agent 第 {i+1} 轮思考 ---")
#
#         # 调用 LLM，带上工具描述
#         response = client.chat.completions.create(
#             model=MODEL,
#             messages=messages,
#             tools=TOOLS,
#             tool_choice="auto",  # 让 LLM 自己决定是否调用工具
#         )
#
#         assistant_message = response.choices[0].message
#
#         # 判断：LLM 是否要调用工具？
#         if assistant_message.tool_calls:
#             # LLM 决定调用工具
#             print(f"LLM 决定调用工具！")
#
#             # 把 LLM 的回复（含工具调用请求）加入对话历史
#             messages.append(assistant_message)
#
#             # 逐个执行工具调用
#             for tool_call in assistant_message.tool_calls:
#                 func_name = tool_call.function.name
#                 func_args = json.loads(tool_call.function.arguments)
#
#                 print(f"  → 调用工具：{func_name}({func_args})")
#
#                 # 执行对应的 Python 函数
#                 result = TOOL_MAP[func_name](**func_args)
#                 print(f"  ← 工具返回：{result}")
#
#                 # 把工具结果加入对话历史（LLM 下一轮会看到这个结果）
#                 messages.append(
#                     {
#                         "role": "tool",
#                         "tool_call_id": tool_call.id,
#                         "content": result,
#                     }
#                 )
#         else:
#             # LLM 直接给出最终回答（不需要工具）
#             final_answer = assistant_message.content
#             print(f"\nAgent 最终回答：{final_answer}")
#             return final_answer
#
#     return "抱歉，处理超时，请重试。"


# --- LangChain 版：create_agent 内部封装了上面整个循环 ---
agent = create_agent(
    model="openai:gpt-4.1-mini",                       # 模型（自动用 GITHUB_TOKEN 认证）
    tools=[get_weather, calculate, search_knowledge],   # 直接传函数列表
    system_prompt="你是一个智能客服助手，请用中文回答。",
)


# ============================================================
# 第五步：运行演示
# ============================================================

if __name__ == "__main__":
    print("\n" + "=" * 60)
    print("  AI Agent 学习演示（LangChain 版）")
    print("  输入 'quit' 退出")
    print("=" * 60)

    demo_questions = [
        "北京今天天气怎么样？",          # → 会调用 get_weather
        "帮我算一下 (15 + 27) * 3",     # → 会调用 calculate
        "你们的退货政策是什么？",         # → 会调用 search_knowledge
        "你好，请问你是谁？",            # → 不调用工具，直接回答
    ]

    print("\n📚 自动演示模式：\n")
    for q in demo_questions:
        print(f"\n{'='*50}")
        print(f"用户：{q}")
        result = agent.invoke({"messages": [{"role": "user", "content": q}]})
        print(f"Agent：{result['messages'][-1].content}")

    # 交互模式
    print("\n💬 进入交互模式，你可以自由提问：\n")
    while True:
        user_input = input("你：").strip()
        if user_input.lower() in ("quit", "exit", "q"):
            print("再见！")
            break
        if user_input:
            result = agent.invoke({"messages": [{"role": "user", "content": user_input}]})
            print(f"Agent：{result['messages'][-1].content}")
