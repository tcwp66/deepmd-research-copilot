import argparse
import os

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import chromadb
import httpx
from chromadb.utils.embedding_functions import SentenceTransformerEmbeddingFunction
from openai import OpenAI


DB_DIR = "vector_db/chroma"
COLLECTION_NAME = "atomsim_knowledge"
EMBEDDING_MODEL = "BAAI/bge-m3"
OLLAMA_BASE_URL = "http://localhost:11434/v1"
OLLAMA_MODEL = "qwen2.5:7b-instruct"


def get_collection():
    embedding_function = SentenceTransformerEmbeddingFunction(
        model_name=EMBEDDING_MODEL,
        local_files_only=True,
    )
    client = chromadb.PersistentClient(path=DB_DIR)
    return client.get_collection(
        name=COLLECTION_NAME,
        embedding_function=embedding_function,
    )


def retrieve(question: str, top_k: int = 5, category: str | None = None):
    collection = get_collection()

    where = None
    if category:
        where = {"category": category}

    return collection.query(
        query_texts=[question],
        n_results=top_k,
        where=where,
    )


def build_context(results) -> tuple[str, list[dict]]:
    context_blocks = []
    sources = []

    documents = results["documents"][0]
    metadatas = results["metadatas"][0]
    distances = results.get("distances", [[]])[0]

    for idx, doc in enumerate(documents, start=1):
        meta = metadatas[idx - 1]
        distance = distances[idx - 1] if idx - 1 < len(distances) else None
        source = {
            "index": idx,
            "category": meta.get("category", ""),
            "topic": meta.get("topic", ""),
            "source_path": meta.get("source_path", ""),
            "distance": distance,
        }
        sources.append(source)

        context_blocks.append(
            "\n".join(
                [
                    f"[参考资料 {idx}]",
                    f"category: {source['category']}",
                    f"topic: {source['topic']}",
                    f"source_path: {source['source_path']}",
                    "content:",
                    doc,
                ]
            )
        )

    return "\n\n".join(context_blocks), sources


def generate_answer(question: str, context: str, model: str = OLLAMA_MODEL):
    client = OpenAI(
        base_url=OLLAMA_BASE_URL,
        api_key="ollama",
        http_client=httpx.Client(trust_env=False),
    )

    prompt = f"""
你是一个熟悉 Gaussian、DeepMD、DP-GEN 和机器学习力场的科研助手。

请只根据下面的参考资料回答问题。
如果参考资料不足，请明确说“不确定”，不要编造。
回答中需要引用参考资料编号，例如：[参考资料 1]。

用户问题：
{question}

参考资料：
{context}

请按下面结构回答：
1. 结论
2. 可能原因
3. 排查步骤
4. 建议修改
5. 参考来源
""".strip()

    response = client.chat.completions.create(
        model=model,
        messages=[
            {
                "role": "system",
                "content": "你是严谨的科研 RAG 问答助手，回答必须基于给定资料。",
            },
            {"role": "user", "content": prompt},
        ],
        temperature=0.2,
    )

    return response.choices[0].message.content


def main():
    parser = argparse.ArgumentParser(description="Ask local Ollama with RAG context.")
    parser.add_argument("question", help="Question to ask.")
    parser.add_argument("--top-k", type=int, default=5, help="Number of chunks to retrieve.")
    parser.add_argument("--category", default=None, help="Optional category filter.")
    parser.add_argument("--model", default=OLLAMA_MODEL, help="Ollama model name.")
    args = parser.parse_args()

    results = retrieve(args.question, top_k=args.top_k, category=args.category)
    context, sources = build_context(results)
    answer = generate_answer(args.question, context, model=args.model)

    print("\n=== Answer ===\n")
    print(answer)

    print("\n=== Retrieved Sources ===\n")
    for source in sources:
        distance = source["distance"]
        distance_text = f"{distance:.4f}" if isinstance(distance, float) else "N/A"
        print(
            f"[{source['index']}] "
            f"{source['category']} | {source['topic']} | distance={distance_text}"
        )
        print(f"    {source['source_path']}")


if __name__ == "__main__":
    main()
