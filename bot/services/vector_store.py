"""ChromaDB vector store service."""
from __future__ import annotations

import json
import uuid
from typing import Any, Dict, List, Optional, Tuple

import chromadb
import structlog
from chromadb.config import Settings as ChromaSettings

from bot.config import settings
from bot.services.embeddings import EmbeddingService

logger = structlog.get_logger(__name__)


class VectorStoreService:
    """Manages document storage and retrieval via ChromaDB."""

    def __init__(
        self,
        host: str = settings.chroma_host,
        port: int = settings.chroma_port,
        collection_name: str = settings.chroma_collection,
    ) -> None:
        self.host = host
        self.port = port
        self.collection_name = collection_name
        self._client: chromadb.AsyncHttpClient | None = None
        self._collection: Any = None
        self.embedding_service = EmbeddingService()

    async def init_collection(self) -> None:
        """Initialize the ChromaDB client and collection."""
        self._client = await chromadb.AsyncHttpClient(
            host=self.host,
            port=self.port,
            settings=ChromaSettings(anonymized_telemetry=False),
        )
        self._collection = await self._client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"},
        )
        count = await self._collection.count()
        logger.info(
            "Vector store initialized",
            collection=self.collection_name,
            existing_docs=count,
        )

    async def add_documents(
        self,
        texts: List[str],
        metadatas: List[Dict[str, Any]],
        user_id: Optional[int] = None,
    ) -> List[str]:
        """Add documents to the vector store. Returns list of IDs."""
        if self._collection is None:
            raise RuntimeError("Vector store not initialized. Call init_collection() first.")

        # Generate unique IDs
        doc_ids = [str(uuid.uuid4()) for _ in texts]

        # Add user_id to metadata if provided
        if user_id is not None:
            for meta in metadatas:
                meta["user_id"] = str(user_id)

        # Generate embeddings
        logger.info("Generating embeddings", count=len(texts))
        embeddings = await self.embedding_service.embed_batch(texts)

        # Store in ChromaDB
        await self._collection.add(
            ids=doc_ids,
            documents=texts,
            embeddings=embeddings,
            metadatas=metadatas,
        )

        logger.info(
            "Documents added to vector store",
            count=len(texts),
            collection=self.collection_name,
        )
        return doc_ids

    async def query(
        self,
        query_text: str,
        n_results: int = settings.retrieval_top_k,
        user_id: Optional[int] = None,
        where: Optional[Dict[str, Any]] = None,
    ) -> List[Tuple[str, float, Dict[str, Any]]]:
        """Query the vector store for similar documents.

        Returns list of (text, score, metadata) tuples.
        """
        if self._collection is None:
            raise RuntimeError("Vector store not initialized.")

        query_embedding = await self.embedding_service.embed(query_text)

        # Build where filter
        where_filter = where or {}
        if user_id is not None:
            where_filter["user_id"] = str(user_id)

        query_kwargs: Dict[str, Any] = {
            "query_embeddings": [query_embedding],
            "n_results": n_results,
            "include": ["documents", "distances", "metadatas"],
        }
        if where_filter:
            query_kwargs["where"] = where_filter

        results = await self._collection.query(**query_kwargs)

        documents = results["documents"][0] if results["documents"] else []
        distances = results["distances"][0] if results["distances"] else []
        metadatas = results["metadatas"][0] if results["metadatas"] else []

        # Convert cosine distance to similarity score
        scored_results = [
            (doc, 1.0 - dist, meta)
            for doc, dist, meta in zip(documents, distances, metadatas)
        ]

        logger.debug(
            "Vector store query complete",
            query_len=len(query_text),
            n_results=len(scored_results),
            top_score=scored_results[0][1] if scored_results else 0,
        )
        return scored_results

    async def delete_by_ids(self, ids: List[str]) -> None:
        """Delete documents by their IDs."""
        if self._collection is None:
            raise RuntimeError("Vector store not initialized.")

        await self._collection.delete(ids=ids)
        logger.info("Documents deleted", count=len(ids))

    async def delete_by_user(self, user_id: int) -> int:
        """Delete all documents for a user. Returns count deleted."""
        if self._collection is None:
            raise RuntimeError("Vector store not initialized.")

        results = await self._collection.get(
            where={"user_id": str(user_id)},
            include=["ids"],
        )
        ids = results.get("ids", [])
        if ids:
            await self._collection.delete(ids=ids)

        logger.info("User documents deleted", user_id=user_id, count=len(ids))
        return len(ids)

    async def get_collection_stats(self) -> Dict[str, Any]:
        """Get statistics about the vector store."""
        if self._collection is None:
            raise RuntimeError("Vector store not initialized.")

        count = await self._collection.count()
        return {
            "collection": self.collection_name,
            "total_documents": count,
            "host": self.host,
            "port": self.port,
        }
