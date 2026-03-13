# 🤖 Telegram RAG Assistant

[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Docker](https://img.shields.io/badge/docker-%230db7ed.svg?logo=docker&logoColor=white)](https://www.docker.com/)
[![aiogram](https://img.shields.io/badge/aiogram-3.x-blue)](https://docs.aiogram.dev/)

Production-grade Telegram bot with a full **Retrieval-Augmented Generation (RAG)** pipeline. Upload PDFs and text files, then ask questions — the bot finds relevant passages and generates accurate answers using local LLMs via Ollama.

---

## ✨ Features

- 📄 **Document ingestion** — PDF, TXT, Markdown support via LangChain loaders
- 🧠 **Vector search** — ChromaDB with nomic-embed-text embeddings
- 💬 **Conversational RAG** — context-aware answers with conversation history
- 🔒 **Per-user isolation** — each user's documents are separate
- ⚡ **Streaming responses** — real-time token streaming from Ollama
- 🛡️ **Rate limiting** — token bucket throttling per user
- 👮 **Admin panel** — `/stats`, `/users`, `/clear_db` commands
- 🐳 **Docker Compose** — one-command deployment with ChromaDB + Ollama
- 📊 **Usage tracking** — SQLAlchemy models for users, sessions, query logs

---

## 🏗️ Architecture

```
┌─────────────────────────────────────────────────────────┐
│                   Telegram Bot (aiogram 3)                │
│                                                           │
│  ┌──────────┐  ┌──────────┐  ┌──────────┐  ┌─────────┐  │
│  │ messages │  │documents │  │  admin   │  │  FSM    │  │
│  └────┬─────┘  └────┬─────┘  └────┬─────┘  └────┬────┘  │
│       │              │              │              │       │
│  ┌────▼──────────────▼──────────────▼──────────────┐     │
│  │              Middleware Stack                    │     │
│  │   AuthMiddleware  →  ThrottlingMiddleware        │     │
│  └─────────────────────────────────────────────────┘     │
└─────────────────────────────┬───────────────────────────┘
                              │
              ┌───────────────▼───────────────┐
              │         RAG Pipeline           │
              │                               │
              │  Question → Embed → Retrieve  │
              │       → Generate → Answer     │
              └───┬────────────┬──────────────┘
                  │            │
    ┌─────────────▼──┐   ┌─────▼──────────┐
    │   ChromaDB     │   │    Ollama       │
    │                │   │                │
    │  Vector Store  │   │  llama3 (LLM)  │
    │  nomic-embed   │   │  nomic-embed   │
    └────────────────┘   └────────────────┘
                  │
    ┌─────────────▼──────────────┐
    │    SQLite (SQLAlchemy)     │
    │                            │
    │  users / sessions /        │
    │  messages / documents /    │
    │  query_logs                │
    └────────────────────────────┘
```

---

## 🚀 Quick Start

### Prerequisites

- Docker & Docker Compose
- Telegram Bot Token ([@BotFather](https://t.me/BotFather))
- GPU recommended for Ollama (CPU works but is slow)

### 1. Clone and configure

```bash
git clone https://github.com/DRVMR/telegram-rag-assistant.git
cd telegram-rag-assistant
cp .env.example .env
# Edit .env with your BOT_TOKEN and ADMIN_IDS
```

### 2. Pull Ollama models

```bash
docker compose up ollama -d
docker compose exec ollama ollama pull llama3
docker compose exec ollama ollama pull nomic-embed-text
```

### 3. Start the bot

```bash
docker compose up -d
docker compose logs -f bot
```

---

## ⚙️ Configuration

| Variable | Default | Description |
|----------|---------|-------------|
| `BOT_TOKEN` | required | Telegram Bot API token |
| `ADMIN_IDS` | `""` | Comma-separated admin Telegram IDs |
| `OLLAMA_MODEL` | `llama3` | LLM model for generation |
| `OLLAMA_EMBED_MODEL` | `nomic-embed-text` | Embedding model |
| `CHROMA_HOST` | `localhost` | ChromaDB host |
| `CHUNK_SIZE` | `500` | Token chunk size |
| `RETRIEVAL_TOP_K` | `5` | Chunks to retrieve per query |
| `MAX_REQUESTS_PER_WINDOW` | `20` | Rate limit per 60s window |

---

## 📖 Bot Commands

| Command | Description |
|---------|-------------|
| `/start` | Welcome message |
| `/upload` | Upload a document |
| `/ask` | Ask a question |
| `/stats` | Your usage stats |
| `/clear` | Delete your documents |
| `/help` | Show help |
| `/admin` | Admin panel (admins only) |
| `/users` | List users (admins only) |
| `/clear_db` | Clear all data (admins only) |

---

## 🛠 Development

```bash
# Install dependencies
pip install -r requirements.txt

# Run locally (needs Ollama + ChromaDB running)
cp .env.example .env
python -m bot.main

# Bulk ingest documents
python scripts/ingest_documents.py ./my-docs/

# Evaluate RAG quality
python scripts/evaluate_rag.py
```

---

## 📁 Project Structure

```
telegram-rag-assistant/
├── bot/
│   ├── handlers/       # Telegram message/command handlers
│   ├── services/       # RAG pipeline, LLM, vector store
│   ├── db/             # SQLAlchemy models and CRUD
│   ├── middlewares/    # Auth and throttling
│   └── keyboards/      # Inline keyboard factories
├── scripts/
│   ├── ingest_documents.py
│   └── evaluate_rag.py
├── docker-compose.yml
├── Dockerfile
└── requirements.txt
```

---

## 📄 License

MIT © 2025 DRVMR
