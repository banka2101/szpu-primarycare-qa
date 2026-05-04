# rag.py
# RAG（检索增强生成）模块
# 核心逻辑：
#   1. 启动时检查ChromaDB是否已存在，存在则直接加载，不重新构建
#   2. 不存在则读取knowledge_base目录下的文本文件，切片，向量化，存入ChromaDB
#   3. 提供retrieve(question)接口，返回最相关的文本片段，拼入Prompt给模型参考
#
# 嵌入模型：从魔搭社区下载的 iic/nlp_corom_sentence-embedding_chinese-base
# 向量数据库：ChromaDB（本地持久化存储）

import os
from dotenv import load_dotenv

load_dotenv()

# 设置国内HuggingFace镜像，必须在导入任何HuggingFace相关库之前设置
# 如果用魔搭下载的本地模型，这行不影响功能，保留即可
hf_endpoint = os.getenv("HF_ENDPOINT", "https://hf-mirror.com")
os.environ["HF_ENDPOINT"] = hf_endpoint

from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma

# 从.env读取配置，没有则使用默认值
KNOWLEDGE_DIR = os.getenv("KNOWLEDGE_DIR", "./knowledge_base")   # 知识库文件目录
CHROMA_DIR    = os.getenv("CHROMA_DIR", "./chroma_db")           # ChromaDB存储目录
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "./model_cache/embedding")  # 嵌入模型路径
EMBEDDING_CACHE = os.getenv("EMBEDDING_CACHE", "./model_cache")  # 模型缓存目录

# 全局变量：存储向量数据库和嵌入模型实例，避免重复加载
_vector_db  = None
_embeddings = None


def _load_embeddings():
    """
    加载嵌入模型（只加载一次，之后全局复用）。
    支持本地路径（魔搭下载的模型）和HuggingFace模型名称两种方式。
    """
    global _embeddings
    if _embeddings is None:
        print(f"[RAG] 正在加载嵌入模型: {EMBEDDING_MODEL}")
        _embeddings = HuggingFaceEmbeddings(
            model_name=EMBEDDING_MODEL,
            cache_folder=EMBEDDING_CACHE
        )
        print("[RAG] 嵌入模型加载完成")
    return _embeddings


def _chroma_exists() -> bool:
    """
    检查ChromaDB向量数据库是否已经构建过。
    通过判断目录是否存在且不为空来确认。
    """
    if not os.path.exists(CHROMA_DIR):
        return False
    # 目录存在但里面是空的，也视为未构建
    files = os.listdir(CHROMA_DIR)
    return len(files) > 0


def _build_db():
    """
    从knowledge_base目录构建ChromaDB向量数据库。
    只在数据库不存在时调用一次，之后直接加载已有数据库。
    支持 .txt 和 .md 格式的文件。
    """
    print(f"[RAG] 开始构建知识库，读取目录: {KNOWLEDGE_DIR}")

    # 如果知识库目录不存在，自动创建并提示用户放文件
    if not os.path.exists(KNOWLEDGE_DIR):
        os.makedirs(KNOWLEDGE_DIR)
        print(f"[RAG] 知识库目录不存在，已创建: {KNOWLEDGE_DIR}")
        print("[RAG] 请将医疗知识.txt文件放入该目录后重启程序")
        return None

    # 遍历目录，读取所有.txt和.md文件
    docs = []
    for filename in os.listdir(KNOWLEDGE_DIR):
        filepath = os.path.join(KNOWLEDGE_DIR, filename)

        if filename.endswith(".txt"):
            try:
                # 先尝试UTF-8编码，失败则改用GBK（兼容旧版Windows创建的文件）
                try:
                    loader = TextLoader(filepath, encoding="utf-8")
                    docs.extend(loader.load())
                except Exception:
                    loader = TextLoader(filepath, encoding="gbk")
                    docs.extend(loader.load())
                print(f"[RAG] 已加载: {filename}")
            except Exception as e:
                print(f"[RAG] 加载失败 {filename}: {e}")

        elif filename.endswith(".md"):
            try:
                loader = TextLoader(filepath, encoding="utf-8")
                docs.extend(loader.load())
                print(f"[RAG] 已加载: {filename}")
            except Exception as e:
                print(f"[RAG] 加载失败 {filename}: {e}")

    if not docs:
        print("[RAG] 知识库目录为空，RAG功能将不可用")
        return None

    print(f"[RAG] 共加载 {len(docs)} 个文件，开始切片...")

    # 文本切片
    # chunk_size=400：每块最多400字，大约覆盖一个完整的医学概念段落
    # chunk_overlap=50：相邻块重叠50字，防止重要信息刚好被切断在边界
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=400,
        chunk_overlap=50
    )
    chunks = splitter.split_documents(docs)
    print(f"[RAG] 切片完成，共 {len(chunks)} 个文本块，开始向量化并存入ChromaDB...")

    # 向量化并存入ChromaDB（这一步耗时较长，首次构建需要等待）
    embeddings = _load_embeddings()
    db = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=CHROMA_DIR
    )
    db.persist()
    print(f"[RAG] 知识库构建完成，已保存至: {CHROMA_DIR}")
    return db


def init_rag() -> bool:
    """
    初始化RAG模块，在app.py启动时调用一次。
    - ChromaDB已存在：直接加载，秒级完成
    - ChromaDB不存在：重新构建（首次较慢，取决于知识库大小）
    返回True表示初始化成功，False表示失败（知识库为空等情况）
    """
    # 先检查RAG开关，false直接跳过不初始化
    if os.getenv("RAG_ENABLED", "true").strip().lower() == "false":
        print("[RAG] 已通过配置关闭（RAG_ENABLED=false）")
        return False

    global _vector_db

    embeddings = _load_embeddings()

    if _chroma_exists():
        # 已有数据库，直接加载，不重新构建
        print(f"[RAG] 检测到已有知识库，直接加载: {CHROMA_DIR}")
        _vector_db = Chroma(
            persist_directory=CHROMA_DIR,
            embedding_function=embeddings
        )
        print("[RAG] 知识库加载完成")
    else:
        # 没有数据库，重新从知识库文件构建
        print("[RAG] 未检测到知识库，开始构建（首次较慢，请耐心等待）...")
        _vector_db = _build_db()

    return _vector_db is not None


def retrieve(question: str, k: int = 3) -> str:
    """
    根据用户问题检索最相关的知识库片段。
    k=3：返回相似度最高的3个文本块。
    返回格式化后的字符串，直接拼入Prompt供模型参考。
    如果检索失败或数据库未初始化，返回空字符串。
    """
    if _vector_db is None:
        return ""

    try:
        # 用向量相似度搜索，返回最相关的k个文本块
        docs = _vector_db.similarity_search(question, k=k)
        if not docs:
            return ""
        # 用分割线拼接多个片段，方便模型识别不同来源的边界
        context = "\n---\n".join([doc.page_content for doc in docs])
        return context
    except Exception as e:
        print(f"[RAG] 检索出错: {e}")
        return ""