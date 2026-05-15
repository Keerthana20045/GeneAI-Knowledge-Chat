import os
from typing import Any, Dict, List, Optional

import chromadb
from chromadb.config import Settings


class ChromaStore:
    def __init__(self, persist_directory: str = "chroma_db", embedding_client: Any = None):
        self.persist_directory = persist_directory
        os.makedirs(self.persist_directory, exist_ok=True)
        self.client = chromadb.Client(
            Settings(
                is_persistent=True,
                persist_directory=self.persist_directory,
            )
        )
        self.collection_name = "knowledge_base"
        self.embedding_client = embedding_client
        self.collection = None

    def ensure_collection(self) -> None:
        try:
            self.collection = self.client.get_collection(name=self.collection_name)
        except chromadb.errors.NotFoundError:
            self.collection = self.client.create_collection(name=self.collection_name)

    def add_documents(self, texts: List[str], metadatas: List[Dict[str, Any]]) -> None:
        if not texts:
            return
        if self.collection is None:
            self.ensure_collection()

        embeddings = None
        if self.embedding_client:
            embeddings = self.embedding_client.embed_texts(texts)

        ids = [f"doc-{idx}-{os.urandom(4).hex()}" for idx in range(len(texts))]
        self.collection.add(
            documents=texts,
            metadatas=metadatas,
            ids=ids,
            embeddings=embeddings,
        )

    def similarity_search(self, query: str, top_k: int = 4) -> List[Dict[str, Any]]:
        if self.collection is None:
            self.ensure_collection()

        if self.embedding_client is None:
            return []

        query_embedding = self.embedding_client.embed_texts([query])[0]
        result = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=top_k,
            include=["documents", "metadatas"],
        )

        documents = result.get("documents", [[]])[0]
        metadatas = result.get("metadatas", [[]])[0]
        return [
            {"document": doc, "metadata": meta}
            for doc, meta in zip(documents, metadatas)
        ]

