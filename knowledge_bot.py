import os
import glob

from dotenv import load_dotenv
from langchain_community.document_loaders import TextLoader, PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_chroma import Chroma
from langchain_classic.chains import RetrievalQA

load_dotenv()

class KnowledgeBaseBot:
    def __init__(self, knowledge_dir="knowledge_base"):
        self.knowledge_dir = knowledge_dir
        self.vector_store = None
        self.qa_chain = None
        
    def load_documents(self):
        """加载目录下的所有文档"""
        documents = []
        
        for file_path in glob.glob(f"{self.knowledge_dir}/*.txt"):
            loader = TextLoader(file_path, encoding="utf-8")
            documents.extend(loader.load())
            print(f"已加载: {file_path}")
        
        for file_path in glob.glob(f"{self.knowledge_dir}/*.pdf"):
            loader = PyPDFLoader(file_path)
            documents.extend(loader.load())
            print(f"已加载: {file_path}")
        
        return documents
    
    def build_knowledge_base(self):
        """构建知识库"""
        print("正在加载文档...")
        documents = self.load_documents()
        
        if not documents:
            print("未找到文档，请将txt或pdf文件放入 knowledge_base 目录")
            return False
        
        print("正在切分文档...")
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=500,
            chunk_overlap=50,
            separators=["\n\n", "\n", "。", "！", "？", "；", "，", " ", ""]
        )
        chunks = text_splitter.split_documents(documents)
        print(f"文档已切分为 {len(chunks)} 个片段")
        
        print("正在构建向量索引...")
        
        # ========== 关键修改：GitHub Models 配置 ==========
        # 使用 OpenAI Embeddings 但指向 GitHub Models 端点
        embeddings = OpenAIEmbeddings(
            model="text-embedding-3-small",
            openai_api_key=os.getenv("GITHUB_TOKEN"),
            openai_api_base="https://models.github.ai/inference"
        )
        
        self.vector_store = Chroma.from_documents(
            chunks, 
            embeddings,
            persist_directory="./chroma_db"
        )
        
        # 创建 Chat Model，使用 GitHub Models 支持的模型
        llm = ChatOpenAI(
            model="gpt-4.1-mini",  # 推荐使用这个，稳定且免费
            openai_api_key=os.getenv("GITHUB_TOKEN"),
            openai_api_base="https://models.github.ai/inference/v1",
            temperature=0,
            max_tokens=1000
        )
        
        self.qa_chain = RetrievalQA.from_chain_type(
            llm=llm,
            retriever=self.vector_store.as_retriever(
                search_kwargs={"k": 3}
            ),
            return_source_documents=True
        )
        
        print("知识库构建完成！")
        return True
    
    def load_knowledge_base(self):
        """加载已有的知识库"""
        embeddings = OpenAIEmbeddings(
            model="text-embedding-3-small",
            openai_api_key=os.getenv("GITHUB_TOKEN"),
            openai_api_base="https://models.github.ai/inference"
        )
        self.vector_store = Chroma(
            persist_directory="./chroma_db",
            embedding_function=embeddings
        )
        
        llm = ChatOpenAI(
            model="gpt-4.1-mini",
            openai_api_key=os.getenv("GITHUB_TOKEN"),
            openai_api_base="https://models.github.ai/inference/v1",
            temperature=0
        )
        
        self.qa_chain = RetrievalQA.from_chain_type(
            llm=llm,
            retriever=self.vector_store.as_retriever(search_kwargs={"k": 3}),
            return_source_documents=True
        )
        print("知识库已加载")
        return True
    
    def ask(self, question):
        """提问"""
        if not self.qa_chain:
            return {"answer": "请先构建或加载知识库", "sources": []}
        
        result = self.qa_chain({"query": question})
        answer = result["result"]
        sources = [doc.page_content[:100] + "..." for doc in result["source_documents"]]
        
        return {
            "answer": answer,
            "sources": sources
        }


def main():
    bot = KnowledgeBaseBot()
    
    if os.path.exists("./chroma_db"):
        print("检测到已有知识库，正在加载...")
        bot.load_knowledge_base()
    else:
        print("未检测到知识库，开始构建...")
        if not bot.build_knowledge_base():
            print("构建失败，请检查 knowledge_base 目录")
            return
    
    print("\n" + "="*50)
    print("智能客服机器人已启动（GitHub Models 免费版）")
    print("输入 'exit' 退出，输入 'rebuild' 重建知识库")
    print("="*50 + "\n")
    
    while True:
        question = input("\n用户: ")
        
        if question.lower() == 'exit':
            print("再见！")
            break
        elif question.lower() == 'rebuild':
            print("正在重建知识库...")
            bot.build_knowledge_base()
            print("重建完成！")
            continue
        
        if not question.strip():
            continue
        
        print("机器人: ", end="", flush=True)
        result = bot.ask(question)
        print(result["answer"])


if __name__ == "__main__":
    main()