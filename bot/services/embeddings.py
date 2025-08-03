"""Embedding service using Ollama nomic-embed-text."""
from __future__ import annotations

import asyncio
from typing import List

import httpx
import structlog

from bot.config import settings

logger = structlog.get_logger(__name__)


class EmbeddingService:
    """Generates text embeddings via Ollama API."""

    def __init__(
        self,
        base_url: str = settings.ollama_base_url,
        model: str = settings.ollama_embed_model,
        timeout: float = 60.0,
        max_retries: int = 3,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout = timeout
        self.max_retries = max_retries
        self._client: httpx.AsyncClient | None = None

    async def _get_client(self) -> httpx.AsyncClient:
        """Get or create HTTP client."""
        if self._client is None or self._client.is_closed:
            self._client = httpx.AsyncClient(
                base_url=self.base_url,
                timeout=self.timeout,
            )
        return self._client

    async def close(self) -> None:
        """Close HTTP client."""
        if self._client and not self._client.is_closed:
            await self._client.aclose()

    async def embed(self, text: str) -> List[float]:
        """Generate embedding for a single text."""
        client = await self._get_client()

        for attempt in range(self.max_retries):
            try:
                response = await client.post(
                    "/api/embeddings",
                    json={"model": self.model, "prompt": text},
                )
                response.raise_for_status()
                data = response.json()
                embedding = data["embedding"]
                logger.debug(
                    "Generated embedding",
                    model=self.model,
                    text_len=len(text),
                    embedding_dim=len(embedding),
                )
                return embedding
            except httpx.HTTPError as e:
                logger.warning(
                    "Embedding request failed",
                    attempt=attempt + 1,
                    max_retries=self.max_retries,
                    error=str(e),
                )
                if attempt < self.max_retries - 1:
                    await asyncio.sleep(2 ** attempt)
                else:
                    raise RuntimeError(f"Embedding failed after {self.max_retries} attempts: {e}") from e

        raise RuntimeError("Unexpected exit from retry loop")

    async def embed_batch(self, texts: List[str], batch_size: int = 10) -> List[List[float]]:
        """Generate embeddings for multiple texts in batches."""
        all_embeddings: List[List[float]] = []

        for i in range(0, len(texts), batch_size):
            batch = texts[i:i + batch_size]
            logger.info(
                "Embedding batch",
                batch_num=i // batch_size + 1,
                total_batches=(len(texts) + batch_size - 1) // batch_size,
                batch_size=len(batch),
            )

            tasks = [self.embed(text) for text in batch]
            embeddings = await asyncio.gather(*tasks)
            all_embeddings.extend(embeddings)

        logger.info("Batch embedding complete", total=len(all_embeddings))
        return all_embeddings

    async def check_health(self) -> bool:
        """Check if Ollama embedding service is available."""
        try:
            test_embedding = await self.embed("health check")
            return len(test_embedding) > 0
        except Exception as e:
            logger.error("Embedding service health check failed", error=str(e))
            return False
