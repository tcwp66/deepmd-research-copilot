import json
import os
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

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
        model_name="BAAI/bge-m3",
        local_files_only=True,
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
