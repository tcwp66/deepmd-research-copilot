from __future__ import annotations

import os
from pathlib import Path
from typing import Any

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import chromadb
from chromadb.utils.embedding_functions import SentenceTransformerEmbeddingFunction


DB_DIR = "vector_db/chroma"
DB_SQLITE = Path(DB_DIR) / "chroma.sqlite3"
COLLECTION_NAME = "atomsim_knowledge"
EMBEDDING_MODEL = "BAAI/bge-m3"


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


def retrieve(query: str, top_k: int = 5, category: str | None = None) -> dict[str, Any]:
    collection = get_collection()
    where = {"category": category} if category else None
    return collection.query(
        query_texts=[query],
        n_results=top_k,
        where=where,
    )


def flatten_sources(results: dict[str, Any]) -> list[dict[str, Any]]:
    documents = results.get("documents", [[]])[0]
    metadatas = results.get("metadatas", [[]])[0]
    distances = results.get("distances", [[]])[0]
    sources = []
    for idx, doc in enumerate(documents):
        meta = metadatas[idx] if idx < len(metadatas) else {}
        distance = distances[idx] if idx < len(distances) else None
        sources.append(
            {
                "rank": idx + 1,
                "text": doc,
                "category": meta.get("category", ""),
                "topic": meta.get("topic", ""),
                "source_path": meta.get("source_path", ""),
                "distance": distance,
            }
        )
    return sources
