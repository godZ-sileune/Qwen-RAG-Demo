import os
import faiss
import numpy as np

from dotenv import load_dotenv
from openai import OpenAI

# ==========================
# 读取环境变量
# ==========================

load_dotenv()

client = OpenAI(
    api_key=os.getenv("DASHSCOPE_API_KEY"),
    base_url="https://dashscope.aliyuncs.com/compatible-mode/v1"
)

# ==========================
# 读取知识库
# ==========================

def load_text(file_path):

    with open(file_path, "r", encoding="utf-8") as f:
        return f.read()


# ==========================
# 文本切块
# ==========================

def split_text(text, chunk_size=200, overlap=50):

    chunks = []

    start = 0

    while start < len(text):

        end = start + chunk_size

        chunks.append(text[start:end])

        start += chunk_size - overlap

    return chunks


# ==========================
# 获取Embedding
# ==========================

def get_embedding(text):

    response = client.embeddings.create(
        model="text-embedding-v3",
        input=text
    )

    return np.array(
        response.data[0].embedding,
        dtype="float32"
    )


# ==========================
# 建立FAISS索引
# ==========================

def build_index(chunks):

    embeddings = []

    for chunk in chunks:

        embeddings.append(get_embedding(chunk))

    embeddings = np.array(embeddings)

    dimension = embeddings.shape[1]

    index = faiss.IndexFlatL2(dimension)

    index.add(embeddings)

    return index, embeddings


# ==========================
# 检索知识
# ==========================

def search(question, index, chunks):

    question_embedding = get_embedding(question)

    question_embedding = np.array(
        [question_embedding],
        dtype="float32"
    )

    distance, ids = index.search(question_embedding, k=3)

    result = []

    for idx in ids[0]:

        result.append(chunks[idx])

    return result


# ==========================
# 调用Qwen回答
# ==========================

def ask_llm(question, context):

    prompt = f"""
你是一名智慧电缆助手。

下面是知识库内容：

{context}

请仅根据知识库回答问题。

用户问题：

{question}
"""

    response = client.chat.completions.create(

        model="qwen-plus",

        messages=[
            {
                "role": "user",
                "content": prompt
            }
        ]

    )

    return response.choices[0].message.content


# ==========================
# 主程序
# ==========================

def main():

    print("=" * 50)
    print("智慧电缆RAG Demo")
    print("=" * 50)

    text = load_text("knowledge/电缆手册.txt")

    print("读取知识库成功")

    chunks = split_text(text)

    print(f"共切分 {len(chunks)} 个Chunk")

    print("Embedding中...")

    index, embeddings = build_index(chunks)

    print("FAISS索引建立完成")

    while True:

        question = input("\n请输入问题(q退出)：")

        if question.lower() == "q":
            break

        top_chunks = search(question, index, chunks)

        print("\n===== 检索到的知识 =====")

        for i, chunk in enumerate(top_chunks):

            print(f"\n【Chunk {i+1}】")

            print(chunk)

        context = "\n".join(top_chunks)

        answer = ask_llm(question, context)

        print("\n===== AI回答 =====")

        print(answer)


if __name__ == "__main__":
    main()