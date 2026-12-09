import os
from flask import Flask, request, jsonify, render_template, session
from flask_cors import CORS
from Agent.knowledge_bot import KnowledgeBaseBot
from Agent.chat_bot import chat, SYSTEM_PROMPT

app = Flask(__name__)
app.secret_key = os.urandom(24)
CORS(app)

# 知识库机器人（可选）
kb_bot = None
if os.path.exists("./chroma_db"):
    kb_bot = KnowledgeBaseBot()
    kb_bot.load_knowledge_base()

# 存储每个会话的对话历史
chat_histories = {}


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/chat", methods=["POST"])
def api_chat():
    data = request.json
    question = data.get("question", "").strip()
    session_id = data.get("session_id", "default")
    mode = data.get("mode", "free")  # "free" 或 "kb"

    if not question:
        return jsonify({"error": "问题不能为空"}), 400

    # 知识库模式
    if mode == "kb" and kb_bot:
        result = kb_bot.ask(question)
        return jsonify({"answer": result["answer"], "sources": result["sources"]})

    # 自由聊天模式：维护多轮对话上下文
    if session_id not in chat_histories:
        chat_histories[session_id] = [{"role": "system", "content": SYSTEM_PROMPT}]

    history = chat_histories[session_id]
    history.append({"role": "user", "content": question})

    # 只保留最近 20 轮对话，防止 token 超限
    if len(history) > 41:
        history = [history[0]] + history[-40:]
        chat_histories[session_id] = history

    answer = chat(history)
    history.append({"role": "assistant", "content": answer})

    return jsonify({"answer": answer})


@app.route("/api/clear", methods=["POST"])
def clear_history():
    session_id = request.json.get("session_id", "default")
    chat_histories.pop(session_id, None)
    return jsonify({"success": True})


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=False)
