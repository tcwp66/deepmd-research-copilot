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