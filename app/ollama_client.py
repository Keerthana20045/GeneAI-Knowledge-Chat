import os
from typing import List, Dict, Any

import requests


class OllamaClient:
    """Free local AI using Ollama"""
    def __init__(self, base_url: str = "http://localhost:11434", chat_model: str = "tinyllama", embedding_model: str = "nomic-embed-text"):
        self.base_url = base_url
        self.chat_model = chat_model
        self.embedding_model = embedding_model

    def embed_texts(self, texts: List[str]) -> List[List[float]]:
        """Generate embeddings using Ollama"""
        if not texts:
            return []
        embeddings = []
        for text in texts:
            try:
                response = requests.post(
                    f"{self.base_url}/api/embeddings",
                    json={"model": self.embedding_model, "prompt": text},
                    timeout=30
                )
                if response.status_code == 200:
                    embeddings.append(response.json()["embedding"])
                else:
                    raise ValueError(f"Ollama error: {response.text}")
            except Exception as e:
                raise ValueError(f"Failed to connect to Ollama at {self.base_url}. Make sure Ollama is running: {str(e)}")
        return embeddings

    def answer_query(self, question: str, retrieved_documents: List[Dict[str, Any]], history: List[Dict[str, str]]) -> str:
        """Generate answer using Ollama"""
        if not question:
            return ""

        sources = []
        for idx, item in enumerate(retrieved_documents, start=1):
            metadata = item.get("metadata", {})
            chunk_text = item.get("document", "")
            source_label = metadata.get("source", "unknown")
            chunk_id = metadata.get("chunk_id")
            sources.append(
                f"Source {idx}: {source_label} (chunk {chunk_id})\n{chunk_text}"
            )

        context = "\n\n---\n\n".join(sources) if sources else "No document context is available."
        
        prompt = (
            f"You are a helpful knowledge base assistant. Answer only using the information provided in the context.\n\n"
            f"Context:\n{context}\n\n"
            f"Question: {question}\n\n"
            "Provide a concise answer (2-3 sentences max) and cite the source file names when possible."
        )

        try:
            response = requests.post(
                f"{self.base_url}/api/generate",
                json={"model": self.chat_model, "prompt": prompt, "stream": False,"options": {
        "num_ctx": 512
    }},
                timeout=120
            )
            if response.status_code == 200:
                return response.json()["response"].strip()
            else:
                raise ValueError(f"Ollama error: {response.text}")
        except requests.exceptions.ConnectionError:
            raise ValueError(f"Failed to connect to Ollama at {self.base_url}. Make sure Ollama is running.")
        except Exception as e:
            raise ValueError(f"Ollama error: {str(e)}")
