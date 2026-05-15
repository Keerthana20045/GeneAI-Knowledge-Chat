import os
from typing import List, Dict, Any

from openai import OpenAI


class OpenAIClient:
    def __init__(self, api_key: str, chat_model: str = "gpt-3.5-turbo", embedding_model: str = "text-embedding-3-small"):
        if not api_key:
            raise ValueError("OPENAI_API_KEY is required")
        self.client = OpenAI(api_key=api_key)
        self.chat_model = chat_model
        self.embedding_model = embedding_model

    def embed_texts(self, texts: List[str]) -> List[List[float]]:
        if not texts:
            return []
        try:
            result = self.client.embeddings.create(model=self.embedding_model, input=texts)
            return [item.embedding for item in result.data]
        except Exception as e:
            error_msg = str(e)
            if "insufficient_quota" in error_msg:
                raise ValueError("OpenAI quota exceeded. Check your billing: https://platform.openai.com/account/billing/overview")
            if "429" in error_msg or "rate_limit" in error_msg:
                raise ValueError("OpenAI rate limit exceeded. Please try again in a moment.")
            raise

    def answer_query(self, question: str, retrieved_documents: List[Dict[str, Any]], history: List[Dict[str, str]]) -> str:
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
        system_prompt = (
            "You are a helpful knowledge base assistant. Answer only using the information provided in the context. "
            "If the answer cannot safely be derived from the uploaded documents, say that you do not know based on the documents."
        )

        messages = [{"role": "system", "content": system_prompt}]

        for message in history[-8:]:
            messages.append({"role": message["role"], "content": message["content"]})

        user_prompt = (
            f"Context:\n{context}\n\nQuestion: {question}\n\n"
            "Provide a concise answer and cite the source file names when possible."
        )
        messages.append({"role": "user", "content": user_prompt})

        try:
            response = self.client.chat.completions.create(
                model=self.chat_model,
                messages=messages,
                temperature=0.1,
                max_tokens=500,
            )
            return response.choices[0].message.content.strip()
        except Exception as e:
            error_msg = str(e)
            if "insufficient_quota" in error_msg:
                raise ValueError("OpenAI quota exceeded. Check your billing: https://platform.openai.com/account/billing/overview")
            if "429" in error_msg or "rate_limit" in error_msg:
                raise ValueError("OpenAI rate limit exceeded. Please try again in a moment.")
            raise
