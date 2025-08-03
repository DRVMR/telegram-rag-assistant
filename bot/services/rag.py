"""RAG pipeline orchestrating retrieval and generation."""
from __future__ import annotations

import time
from pathlib import Path
from typing import List, Optional, Tuple

import structlog
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader, TextLoader

from bot.config import settings
from bot.services.embeddings import EmbeddingService
from bot.services.llm import LLMService
from bot.services.vector_store import VectorStoreService

logger = structlog.get_logger(__name__)


class RAGPipeline:
    """Orchestrates the full Retrieval-Augmented Generation pipeline."""

    def __init__(
        self,
        vector_store: VectorStoreService,
        llm: Optional[LLMService] = None,
    ) -> None:
        self.vector_store = vector_store
        self.llm = llm or LLMService()
        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=settings.chunk_size,
            chunk_overlap=settings.chunk_overlap,
            separators=["\n\n", "\n", ". ", " ", ""],
        )

    async def ingest_document(
        self,
        file_path: Path,
        user_id: int,
        filename: str,
    ) -> Tuple[int, List[str]]:
        """Load, chunk, embed, and store a document.

        Returns (chunk_count, list_of_chroma_ids).
        """
        logger.info(
            "Ingesting document",
            filename=filename,
            user_id=user_id,
            file_path=str(file_path),
        )

        # Load document
        suffix = file_path.suffix.lower()
        if suffix == ".pdf":
            loader = PyPDFLoader(str(file_path))
        elif suffix in (".txt", ".md"):
            loader = TextLoader(str(file_path), encoding="utf-8")
        else:
            raise ValueError(f"Unsupported file type: {suffix}")

        documents = await asyncio.get_event_loop().run_in_executor(None, loader.load)

        # Split into chunks
        chunks = self.splitter.split_documents(documents)
        logger.info(
            "Document split into chunks",
            filename=filename,
            raw_pages=len(documents),
            chunks=len(chunks),
        )

        if not chunks:
            raise ValueError("Document produced no chunks after splitting")

        # Prepare texts and metadata
        texts = [chunk.page_content for chunk in chunks]
        metadatas = [
            {
                "filename": filename,
                "user_id": str(user_id),
                "chunk_index": str(i),
                "page": str(chunk.metadata.get("page", 0)),
                "source": chunk.metadata.get("source", str(file_path)),
            }
            for i, chunk in enumerate(chunks)
        ]

        # Store in vector store
        ids = await self.vector_store.add_documents(texts, metadatas, user_id=user_id)
        logger.info("Document ingested successfully", filename=filename, chunk_count=len(ids))
        return len(ids), ids

    async def query(
        self,
        question: str,
        user_id: int,
        history: Optional[List[dict]] = None,
    ) -> Tuple[str, int, float]:
        """Run the full RAG pipeline for a user question.

        Returns (response_text, chunks_retrieved, response_time_ms).
        """
        start_time = time.monotonic()
        logger.info("RAG query started", user_id=user_id, query=question[:100])

        # Retrieve relevant chunks
        chunks = await self.vector_store.query(
            query_text=question,
            n_results=settings.retrieval_top_k,
            user_id=user_id,
        )

        logger.info(
            "Chunks retrieved",
            count=len(chunks),
            top_score=chunks[0][1] if chunks else 0,
        )

        # Filter low-relevance chunks
        filtered_chunks = [(text, score, meta) for text, score, meta in chunks if score > 0.3]

        # Generate response
        response = await self.llm.generate(
            query=question,
            context_chunks=filtered_chunks,
            history=history,
        )

        elapsed_ms = int((time.monotonic() - start_time) * 1000)
        logger.info(
            "RAG query completed",
            user_id=user_id,
            chunks_used=len(filtered_chunks),
            response_len=len(response),
            elapsed_ms=elapsed_ms,
        )

        return response, len(filtered_chunks), elapsed_ms


# Fix missing import
import asyncio  # noqa: E402
