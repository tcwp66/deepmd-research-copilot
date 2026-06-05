你现在已经有了 RAG 项目的**第一版种子知识库**。你的 `README.md` 说明：`chunks.jsonl` 里每一行是一个检索 chunk，字段包括 `id`、`category`、`topic`、`source_type`、`source_path`、`tags`、`text`；内容覆盖 Gaussian、DeepMD、DP-GEN、论文内容和代码注释等几类。

我检查了一下你上传的 `chunks.jsonl`，目前大概是：

| 项目       | 情况                                          |
| -------- | ------------------------------------------- |
| chunk 数量 | 26 条                                        |
| 类别       | Gaussian、DeepMD、DP-GEN、Thesis、Code Comments |
| 结构       | 已经是标准 JSONL                                 |
| 下一步      | 直接建向量库，不需要再切分                               |

所以你下一步应该按这个顺序做。

---

# 1. 先不要再整理文档，先把它变成向量库

因为你的 `chunks.jsonl` 已经是整理好的 chunk，每条都有 `text` 和 metadata，所以不需要再做复杂切分。

你现在要做的是：

> `chunks.jsonl` → embedding → Chroma/FAISS 向量库 → 检索测试

建议你项目目录这样放：

```text
atomsim-rag/
├── data/
│   └── chunks.jsonl
├── scripts/
│   ├── build_index.py
│   ├── query_index.py
│   └── eval_retrieval.py
├── vector_db/
├── app.py
├── README.md
└── requirements.txt
```

你现在可以把上传的两个文件放成：

```text
data/chunks.jsonl
README.md
```

---

# 2. 写第一个脚本：build_index.py

这个脚本的作用是把 `chunks.jsonl` 建成 Chroma 向量库。

安装依赖：

```bash
pip install chromadb sentence-transformers tqdm
```

新建：

```bash
mkdir -p scripts data vector_db
```

然后写 `scripts/build_index.py`：

```python
import json
from pathlib import Path

import chromadb
from chromadb.utils.embedding_functions import SentenceTransformerEmbeddingFunction
from tqdm import tqdm


DATA_PATH = Path("data/chunks.jsonl")
DB_DIR = "vector_db/chroma"
COLLECTION_NAME = "atomsim_knowledge"


def load_chunks(path: Path):
    chunks = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            item = json.loads(line)

            chunk_id = item["id"]
            text = item["text"]

            # 把 topic 和 tags 拼进去，有助于检索
            tags = item.get("tags", [])
            topic = item.get("topic", "")
            search_text = (
                f"Topic: {topic}\n"
                f"Tags: {', '.join(tags)}\n"
                f"Content: {text}"
            )

            metadata = {
                "category": item.get("category", ""),
                "topic": item.get("topic", ""),
                "source_type": item.get("source_type", ""),
                "source_path": item.get("source_path", ""),
                "tags": ", ".join(tags),
            }

            chunks.append(
                {
                    "id": chunk_id,
                    "text": search_text,
                    "metadata": metadata,
                }
            )

    return chunks


def main():
    chunks = load_chunks(DATA_PATH)

    embedding_function = SentenceTransformerEmbeddingFunction(
        model_name="BAAI/bge-m3"
    )

    client = chromadb.PersistentClient(path=DB_DIR)

    # 如果重复运行，先删除旧 collection
    try:
        client.delete_collection(COLLECTION_NAME)
    except Exception:
        pass

    collection = client.create_collection(
        name=COLLECTION_NAME,
        embedding_function=embedding_function,
        metadata={"description": "Gaussian / DeepMD / DP-GEN RAG knowledge base"},
    )

    ids = []
    documents = []
    metadatas = []

    for item in chunks:
        ids.append(item["id"])
        documents.append(item["text"])
        metadatas.append(item["metadata"])

    collection.add(
        ids=ids,
        documents=documents,
        metadatas=metadatas,
    )

    print(f"Built Chroma index with {len(chunks)} chunks.")
    print(f"Database saved to: {DB_DIR}")


if __name__ == "__main__":
    main()
```

运行：

```bash
python scripts/build_index.py
```

如果能看到：

```text
Built Chroma index with 26 chunks.
Database saved to: vector_db/chroma
```

说明第一步成功。

---

# 3. 写第二个脚本：query_index.py

这个脚本用于测试检索质量。

`scripts/query_index.py`：

```python
import chromadb
from chromadb.utils.embedding_functions import SentenceTransformerEmbeddingFunction


DB_DIR = "vector_db/chroma"
COLLECTION_NAME = "atomsim_knowledge"


def search(query: str, n_results: int = 5, category: str | None = None):
    embedding_function = SentenceTransformerEmbeddingFunction(
        model_name="BAAI/bge-m3"
    )

    client = chromadb.PersistentClient(path=DB_DIR)
    collection = client.get_collection(
        name=COLLECTION_NAME,
        embedding_function=embedding_function,
    )

    where = None
    if category:
        where = {"category": category}

    results = collection.query(
        query_texts=[query],
        n_results=n_results,
        where=where,
    )

    return results


if __name__ == "__main__":
    queries = [
        "Gaussian force 单位怎么转换？",
        "DeepMD lcurve 收敛结果怎么看？",
        "DP-GEN model deviation 阈值怎么设置？",
        "CdSe@CdS 应变分析主要结论是什么？",
    ]

    for q in queries:
        print("=" * 100)
        print("Query:", q)

        results = search(q, n_results=3)

        for i, doc in enumerate(results["documents"][0]):
            meta = results["metadatas"][0][i]
            dist = results["distances"][0][i]

            print(f"\n[{i + 1}] distance = {dist:.4f}")
            print("category:", meta.get("category"))
            print("topic:", meta.get("topic"))
            print("source:", meta.get("source_path"))
            print(doc[:500])
```

运行：

```bash
python scripts/query_index.py
```

你要看的是：
问 Gaussian 的问题，能不能检索到 Gaussian chunk；
问 DeepMD 的问题，能不能检索到 DeepMD chunk；
问 DP-GEN 的问题，能不能检索到 DP-GEN chunk。

如果这一步能跑通，你的 RAG 已经完成了 50%。

---

# 4. 然后接大模型生成回答

前两步只是“检索”。真正的 RAG 还需要：

> 用户问题 → 检索相关 chunks → 把 chunks 放进 prompt → LLM 生成回答

你可以先用 API，也可以用本地模型。为了一个月内找实习，建议先用 API，速度最快。

逻辑是：

```python
question = "DeepMD force loss 不下降怎么办？"

retrieved_docs = search(question)

context = "\n\n".join(retrieved_docs)

prompt = f"""
你是一个熟悉 Gaussian、DeepMD、DP-GEN 和机器学习力场的科研助手。

请根据下面的参考资料回答问题。
如果资料不足，请明确说明不确定，不要编造。

用户问题：
{question}

参考资料：
{context}

请按照以下结构回答：
1. 可能原因
2. 排查步骤
3. 建议修改
4. 参考来源
"""
```

你暂时不用追求复杂 Agent。第一版先做到：

> 能检索，能回答，能显示来源。

---

# 5. 做一个 Streamlit 页面

你需要一个能展示的 demo。

安装：

```bash
pip install streamlit
```

新建 `app.py`：

```python
import streamlit as st
import chromadb
from chromadb.utils.embedding_functions import SentenceTransformerEmbeddingFunction


DB_DIR = "vector_db/chroma"
COLLECTION_NAME = "atomsim_knowledge"


@st.cache_resource
def load_collection():
    embedding_function = SentenceTransformerEmbeddingFunction(
        model_name="BAAI/bge-m3"
    )
    client = chromadb.PersistentClient(path=DB_DIR)
    collection = client.get_collection(
        name=COLLECTION_NAME,
        embedding_function=embedding_function,
    )
    return collection


def retrieve(query, category=None, n_results=5):
    collection = load_collection()

    where = None
    if category and category != "All":
        where = {"category": category}

    results = collection.query(
        query_texts=[query],
        n_results=n_results,
        where=where,
    )
    return results


st.title("AtomSim-RAG")
st.caption("Gaussian / DeepMD / DP-GEN 科研模拟知识库问答系统")

question = st.text_area(
    "请输入问题",
    value="DeepMD force loss 不下降可能是什么原因？",
)

category = st.selectbox(
    "选择知识类别",
    ["All", "Gaussian", "DeepMD", "DP-GEN", "Thesis", "Code Comments"],
)

top_k = st.slider("检索数量", 1, 10, 5)

if st.button("检索"):
    results = retrieve(question, category=category, n_results=top_k)

    st.subheader("检索结果")

    for i, doc in enumerate(results["documents"][0]):
        meta = results["metadatas"][0][i]
        distance = results["distances"][0][i]

        with st.expander(
            f"{i + 1}. {meta.get('category')} | {meta.get('topic')} | distance={distance:.4f}"
        ):
            st.write(doc)
            st.markdown("**Source path:**")
            st.code(meta.get("source_path", ""))
```

运行：

```bash
streamlit run app.py
```

这时候你就有一个可以展示的最小 demo 了。

---

# 6. 现在你的知识库还太小，下一步要扩充到 100–200 条

你现在只有 26 条 chunk。作为 demo 可以，但作为实习项目还不够扎实。

建议扩充到：

| 类型             |      目标数量 |
| -------------- | --------: |
| Gaussian 报错/参数 |   30–50 条 |
| DeepMD 训练问题    |   30–50 条 |
| DP-GEN 主动学习问题  |   30–50 条 |
| 论文/毕设内容        |      30 条 |
| 代码说明           |      20 条 |
| 总计             | 150–200 条 |

每条继续保持现在这种格式：

```json
{
  "id": "deepmd_loss_001",
  "category": "DeepMD",
  "topic": "force loss 不下降",
  "source_type": "personal_note",
  "source_path": "...",
  "tags": ["DeepMD", "loss", "force", "training"],
  "text": "..."
}
```

你现在这个格式是对的，不要推翻重做。

---

# 7. 必须做一个评估集

不然面试官会觉得你只是“套了个 RAG”。

新建：

```text
data/eval_questions.json
```

内容类似：

```json
[
  {
    "question": "Gaussian force 单位如何从 Hartree/Bohr 转换到 eV/A？",
    "expected_category": "Gaussian",
    "expected_keywords": ["Hartree/Bohr", "eV/A", "27.2113862459", "0.52917721092"]
  },
  {
    "question": "DeepMD lcurve 收敛结果应该怎么看？",
    "expected_category": "DeepMD",
    "expected_keywords": ["lcurve", "force loss", "energy loss", "收敛"]
  },
  {
    "question": "DP-GEN model deviation 的 trust_lo 和 trust_hi 有什么作用？",
    "expected_category": "DP-GEN",
    "expected_keywords": ["model deviation", "candidate", "accurate", "failed", "主动学习"]
  }
]
```

然后写一个简单评估脚本：

| 指标                      | 含义                  |
| ----------------------- | ------------------- |
| Top-1 category accuracy | 第一条结果类别是否正确         |
| Recall@5                | 前 5 条是否包含正确类别/关键词   |
| Keyword hit rate        | 回答是否包含关键术语          |
| Source traceability     | 是否能显示原始 source_path |

简历上就可以写：

> 构建 100+ 条领域问答评估集，评估 RAG 系统在 Gaussian/DeepMD/DP-GEN 问题上的检索召回率与来源可追溯性。

---

# 8. 你接下来 7 天可以这样安排

| 时间    | 任务                     | 产出         |
| ----- | ---------------------- | ---------- |
| Day 1 | 跑通 `build_index.py`    | Chroma 向量库 |
| Day 2 | 跑通 `query_index.py`    | 命令行检索      |
| Day 3 | 做 Streamlit 页面         | 可视化 demo   |
| Day 4 | 接 LLM API              | RAG 问答     |
| Day 5 | 扩充到 80–100 条 chunk     | 更完整知识库     |
| Day 6 | 做 eval_questions.json  | 评估集        |
| Day 7 | 写 README + 截图 + GitHub | 可投简历项目     |

---

# 9. 简历上可以怎么写

等你完成上面步骤后，项目可以这样写：

> **AtomSim-RAG：面向 Gaussian / DeepMD / DP-GEN 的科研模拟知识库问答系统**
> 构建覆盖 Gaussian 报错诊断、DeepMD 训练分析、DP-GEN 主动学习流程和 CdSe/CdS 量子点研究笔记的领域知识库；基于 BGE-M3 embedding 与 Chroma 向量库实现中英文混合语义检索，支持 metadata filtering 和 source tracing；使用 Streamlit 部署交互式问答 demo，并构建领域评估集验证检索召回率与回答准确性。

---

# 10. 你现在最该做的第一件事

现在立刻做这个：

```bash
mkdir -p atomsim-rag/data atomsim-rag/scripts atomsim-rag/vector_db
cp chunks.jsonl atomsim-rag/data/chunks.jsonl
cp README.md atomsim-rag/README.md
cd atomsim-rag
```

然后写：

```text
scripts/build_index.py
scripts/query_index.py
app.py
```

你的第一阶段目标不是“智能问答很完美”，而是先做到：

> **输入问题 → 检索到正确 chunk → 显示 source_path。**

这一步跑通后，再接 LLM 生成回答。
