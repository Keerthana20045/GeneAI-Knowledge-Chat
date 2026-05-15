import os
from io import BytesIO
from typing import List
from fastapi import HTTPException, UploadFile
from pypdf import PdfReader


async def extract_text(file: UploadFile) -> str:
    filename = file.filename or ""
    extension = os.path.splitext(filename)[1].lower()
    data = await file.read()

    if extension == ".pdf" or file.content_type == "application/pdf":
        reader = PdfReader(BytesIO(data))
        pages = [page.extract_text() or "" for page in reader.pages]
        return "\n".join(pages)

    if extension in {".txt", ".md", ".csv"} or file.content_type.startswith("text/"):
        return data.decode("utf-8", errors="replace")

    raise HTTPException(status_code=400, detail=f"Unsupported file type: {filename}")


def chunk_text(text: str, chunk_size: int = 1000, overlap: int = 200) -> List[str]:
    text = text.strip()
    if not text:
        return []

    if len(text) <= chunk_size:
        return [text]

    chunks: List[str] = []
    start = 0
    while start < len(text):
        end = min(start + chunk_size, len(text))
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        start += chunk_size - overlap
    return chunks
