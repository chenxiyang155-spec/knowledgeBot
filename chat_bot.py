import os
from dotenv import load_dotenv
from openai import OpenAI
from langchain_core.prompts import ChatPromptTemplate

load_dotenv()

client = OpenAI(
    api_key=os.getenv("GITHUB_TOKEN"),
    base_url="https://models.github.ai/inference/v1",
)
prompt = ChatPromptTemplate.from_messages([
    ("system", "你是一个Python专家，回答要简洁"),
    ("user", "{input}")
])
SYSTEM_PROMPT = "你是一个友好的智能助手，可以回答任何问题。请用中文回答。"


def chat(messages):
    """调用 GPT 模型进行自由对话，messages 为完整的对话历史"""
    response = client.chat.completions.create(
        model="gpt-4.1-mini",
        messages=messages,
        temperature=0.7,
        max_tokens=1000,
    )
    return response.choices[0].message.content
