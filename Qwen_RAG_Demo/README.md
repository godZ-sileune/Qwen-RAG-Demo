# Qwen_RAG_Demo

这是一个基于 RAG（Retrieval-Augmented Generation）的简单演示项目，演示如何使用本地知识库与 Qwen 模型结合完成问答。

## 项目结构

- `src/rag_demo.py` - 演示脚本入口
- `requirements.txt` - 依赖包清单
- `knowledge/电缆手册.txt` - 知识库内容
- `README.md` - 项目说明文档

## 功能简介

该示例脚本会执行以下流程：

1. 读取本地知识库文档 `knowledge/电缆手册.txt`
2. 将文本分块并计算向量 Embedding
3. 使用 FAISS 建立向量检索索引
4. 根据用户问题检索相关知识片段
5. 将检索到的知识与问题一起发送给 Qwen 模型，生成答案

## 运行前准备

1. 安装 Python 依赖：

```bash
pip install -r requirements.txt
```

2. 在项目根目录创建或更新 `.env` 文件，设置 `DASHSCOPE_API_KEY`：

```env
DASHSCOPE_API_KEY=你的_api_key
```

3. 确认 `knowledge/电缆手册.txt` 已存在并包含所需知识内容。

## 使用方法

在项目根目录运行：

```bash
python src/rag_demo.py
```

运行后会进入交互式问答：

- 输入问题后回车，程序会显示检索到的知识片段并输出 AI 回答
- 输入 `q` 退出程序

## 注意事项

- 请确保已经正确安装 `faiss`、`numpy`、`python-dotenv` 和 `openai` 等依赖。
- 当前示例使用 `qwen-plus` 模型作为生成模型，`text-embedding-v3` 作为 Embedding 模型。
- 如需修改分块大小或检索数量，可在 `src/rag_demo.py` 中调整 `split_text` 与 `search` 函数。

## 扩展建议

- 将知识库拆分为多个文档并合并检索
- 添加缓存机制，避免每次都重新计算 Embedding
- 增加对中文文档的分词处理，提高检索效果
