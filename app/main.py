import os
import uuid
import logging
from pathlib import Path
from typing import List

from dotenv import load_dotenv
from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
from starlette.middleware.sessions import SessionMiddleware

load_dotenv()

logging.basicConfig(level=logging.DEBUG)
logger = logging.getLogger(__name__)

from app.chat_history import ChatHistoryManager
from app.extractors import chunk_text, extract_text
from app.openai_client import OpenAIClient
from app.ollama_client import OllamaClient
from app.schemas import ChatRequest, ChatResponse, HistoryResponse, UploadResponse
from app.storage import ChromaStore

# Configuration
USE_OLLAMA = os.environ.get("USE_OLLAMA", "false").lower() == "true"
OPENAI_API_KEY = os.environ.get("OPENAI_API_KEY")
OLLAMA_BASE_URL = os.environ.get("OLLAMA_BASE_URL", "http://localhost:11434")

if not USE_OLLAMA and not OPENAI_API_KEY:
    raise RuntimeError(
        "Missing OPENAI_API_KEY environment variable. "
        "Set USE_OLLAMA=true to use local Ollama instead (free)"
    )

SESSION_SECRET_KEY = os.environ.get("SESSION_SECRET_KEY", "change-me-before-production")
CHROMA_PERSIST_DIR = os.environ.get("CHROMA_PERSIST_DIR", "chroma_db")
OPENAI_MODEL = os.environ.get("OPENAI_MODEL", "gpt-3.5-turbo")
OPENAI_EMBEDDING_MODEL = os.environ.get("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small")

app = FastAPI(title="GeneAI Knowledge Base Chatbot", version="1.0")
app.add_middleware(SessionMiddleware, secret_key=SESSION_SECRET_KEY)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

BASE_DIR = Path(__file__).resolve().parent
TEMPLATE_PATH = BASE_DIR / "templates" / "index.html"

# Initialize AI client
if USE_OLLAMA:
    logger.info("Using Ollama for AI (local, free)")
    ai_client = OllamaClient(base_url=OLLAMA_BASE_URL)
else:
    logger.info("Using OpenAI API")
    ai_client = OpenAIClient(
        api_key=OPENAI_API_KEY,
        chat_model=OPENAI_MODEL,
        embedding_model=OPENAI_EMBEDDING_MODEL,
    )

chroma_store = ChromaStore(persist_directory=CHROMA_PERSIST_DIR, embedding_client=ai_client)
history_store = ChatHistoryManager()


def get_session_id(request: Request) -> str:
    session_id = request.session.get("session_id")
    if not session_id:
        session_id = str(uuid.uuid4())
        request.session["session_id"] = session_id
    return session_id


@app.on_event("startup")
def startup_event() -> None:
    chroma_store.ensure_collection()


@app.get("/", response_class=HTMLResponse)
def home() -> str:
    return TEMPLATE_PATH.read_text(encoding="utf-8")


@app.post("/upload", response_model=UploadResponse)
async def upload_files(request: Request, files: List[UploadFile] = File(...)) -> UploadResponse:
    try:
        if not files:
            raise HTTPException(status_code=400, detail="Upload at least one PDF or TXT file.")

        session_id = get_session_id(request)
        logger.info(f"Upload started for session: {session_id}, files: {[f.filename for f in files]}")
        documents = []
        metadatas = []

        for upload in files:
            logger.info(f"Processing file: {upload.filename}")
            raw_text = await extract_text(upload)
            logger.info(f"Extracted text length: {len(raw_text)}")
            chunks = chunk_text(raw_text)
            logger.info(f"Created {len(chunks)} chunks")
            for idx, chunk in enumerate(chunks, start=1):
                metadata = {
                    "source": upload.filename,
                    "chunk_id": idx,
                    "session_id": session_id,
                }
                documents.append(chunk)
                metadatas.append(metadata)

        if not documents:
            raise HTTPException(status_code=400, detail="Uploaded files contain no searchable text.")

        logger.info(f"Adding {len(documents)} documents to store")
        chroma_store.add_documents(documents, metadatas)
        logger.info(f"Upload completed successfully")

        return UploadResponse(
            message=f"Stored {len(documents)} text chunks from {len(files)} uploaded file(s).",
            files=[upload.filename for upload in files],
        )
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Upload error: {str(e)}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Upload error: {str(e)}")


@app.post("/chat", response_model=ChatResponse)
async def chat(request: Request, payload: ChatRequest) -> ChatResponse:
    try:
        session_id = get_session_id(request)
        question = payload.question.strip()
        if not question:
            raise HTTPException(status_code=400, detail="Question cannot be empty.")

        history = history_store.get_history(session_id)
        retrieved = chroma_store.similarity_search(question, top_k=4)
        answer = ai_client.answer_query(question, retrieved, history)

        history_store.add_message(session_id, "user", question)
        history_store.add_message(session_id, "assistant", answer)

        return ChatResponse(answer=answer, history=history_store.get_history(session_id))
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Chat error: {str(e)}")


@app.get("/history", response_model=HistoryResponse)
def get_history(request: Request) -> HistoryResponse:
    session_id = get_session_id(request)
    return HistoryResponse(history=history_store.get_history(session_id))


@app.post("/reset")
def reset_conversation(request: Request) -> dict:
    session_id = get_session_id(request)
    history_store.reset(session_id)
    request.session.clear()
    return {"message": "Conversation history cleared."}
