import os
import gradio as gr
from Agent.knowledge_bot import KnowledgeBaseBot

bot = KnowledgeBaseBot()
if os.path.exists("./chroma_db"):
    bot.load_knowledge_base()
else:
    bot.build_knowledge_base()


def chat(message, history):
    result = bot.ask(message)
    return result["answer"]


def rebuild():
    bot.build_knowledge_base()
    return "知识库重建完成！"


with gr.Blocks(title="智能客服机器人") as app:
    gr.Markdown("# 🤖 智能客服机器人")

    chatbot = gr.Chatbot(label="对话")
    msg = gr.Textbox(label="输入问题", placeholder="请输入您的问题...")
    clear = gr.ClearButton([msg, chatbot], value="清空对话")

    def respond(message, chat_history):
        result = bot.ask(message)
        chat_history.append((message, result["answer"]))
        return "", chat_history

    msg.submit(respond, [msg, chatbot], [msg, chatbot])

    with gr.Accordion("管理", open=False):
        rebuild_btn = gr.Button("重建知识库")
        rebuild_output = gr.Textbox(label="状态")
        rebuild_btn.click(rebuild, outputs=rebuild_output)

if __name__ == "__main__":
    app.launch(server_name="0.0.0.0", server_port=7860)
