from typing import List, Optional
from pydantic import BaseModel


class UploadResponse(BaseModel):
    message: str
    files: List[str]


class ChatRequest(BaseModel):
    question: str


class MessageItem(BaseModel):
    role: str
    content: str


class ChatResponse(BaseModel):
    answer: str
    history: List[MessageItem]


class HistoryResponse(BaseModel):
    history: List[MessageItem]
