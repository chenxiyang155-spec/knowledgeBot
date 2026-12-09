import os
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

client = OpenAI(
    api_key=os.getenv("GITHUB_TOKEN"),
    base_url="https://models.github.ai/inference/v1",
)

# ============================================================
# 情绪分析提示词
#
# 关键技巧：
# 1. 明确输出格式（只输出一个词），防止 LLM 啰嗦
# 2. 给出明确的分类选项（积极/消极/中性）
# 3. 用 few-shot 示例让 LLM 理解判断标准
# ============================================================

def analyze_sentiment(user_input: str) -> str:
    """分析用户输入的情绪"""

    prompt = f"""请判断以下用户输入的情绪，输出关键词为：积极、消极、中性。
如果为积极，并附加感谢的说辞，消极附加道歉，中性附加我们会继续努力

示例：
- "太棒了，非常满意！" → 积极
- "垃圾产品，再也不买了" → 消极
- "请问营业时间是几点？" → 中性

用户输入：{user_input}
情绪："""

    response = client.chat.completions.create(
        model="gpt-4.1-mini",
        messages=[{"role": "user", "content": prompt}],
        temperature=0,  # 温度设为0，让输出更确定
        max_tokens=10,
    )
    return response.choices[0].message.content.strip()


# 测试
if __name__ == "__main__":
    test_inputs = [
        "你家产品太差劲了，找客服全在踢皮球，再不解决我就投诉了",
        "收到货了，质量很好，下次还会回购！",
        "请问这个商品有L码吗？",
    ]

    for text in test_inputs:
        sentiment = analyze_sentiment(text)
        print(f"输入：{text}")
        print(f"情绪：{sentiment}\n")
