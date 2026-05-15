# GeneAI Knowledge Base Chatbot

A simple AI-powered knowledge base chatbot using FastAPI, ChromaDB, and OpenAI.

## Features

- FastAPI backend with a modern chat UI
- Upload PDF and TXT files
- Extract text from uploads
- Generate embeddings and store them in ChromaDB
- Use OpenAI for embedding generation and chat responses
- Retrieve answers from uploaded documents (RAG)
- Show source text used for each answer
- Maintain chat history per session
- Docker support for easy deployment

## Requirements

- Python 3.11+
- OpenAI API key
- Docker (optional)

## Installation

1. Clone or copy the repository into your workspace.
2. Create and activate a virtual environment:

```bash
python -m venv .venv
.\.venv\Scripts\activate
```

3. Install dependencies:

```bash
pip install -r requirements.txt
```

4. Set environment variables:

```bash
set OPENAI_API_KEY=your_api_key_here
set SESSION_SECRET_KEY=super-secret-key
```

5. Start the application:

```bash
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

6. Open `http://localhost:8000` in your browser.

## Docker

Build and run the Docker container:

```bash
docker build -t geneai-chat .
docker run --env OPENAI_API_KEY=${OPENAI_API_KEY} -p 8000:8000 geneai-chat
```

Or use Docker Compose:

```bash
cp .env.example .env
# Edit .env to add your keys
docker compose up --build
```

## Environment Variables

- `OPENAI_API_KEY` - required for OpenAI access
- `SESSION_SECRET_KEY` - session middleware secret
- `CHROMA_PERSIST_DIR` - local directory for chroma persistence
- `OPENAI_MODEL` - chat model (default: `gpt-3.5-turbo`)
- `OPENAI_EMBEDDING_MODEL` - embedding model (default: `text-embedding-3-small`)

## Project Structure

- `app/main.py` - FastAPI application and route definitions
- `app/extractors.py` - file extraction and text chunking
- `app/openai_client.py` - OpenAI embeddings and chat helper
- `app/storage.py` - ChromaDB document storage and retrieval
- `app/chat_history.py` - session-based chat history manager
- `app/schemas.py` - request and response models
- `app/templates/index.html` - chat user interface
- `Dockerfile` and `docker-compose.yml` - container support

## Notes

- This implementation stores session history in memory. For production, replace in-memory session storage with a database or Redis.
- Uploaded documents are chunked for more precise retrieval.
- The UI is intentionally minimal and clean for fast iteration.
