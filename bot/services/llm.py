"""LLM service for generating responses via Ollama."""
from __future__ import annotations

import asyncio
import json
from typing import AsyncGenerator, List, Optional

import httpx
import structlog

from bot.config import settings

logger = structlog.get_logger(__name__)


SYSTEM_PROMPT = """You are a helpful AI assistant with access to a knowledge base of documents provided by the user. 
Answer questions based on the provided context. If the context doesn't contain enough information to answer the question, 
say so clearly and offer to help with what you do know. Be concise and accurate.

When referencing information from the documents, indicate which document it came from if the metadata is available."""


class LLMService:
    """Interfaces with Ollama for text generation."""

    def __init__(
        self,
        base_url: str = settings.ollama_base_url,
        model: str = settings.ollama_model,
        timeout: float = 120.0,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout = timeout

    def _build_prompt(
        self,
        query: str,
        context_chunks: List[tuple[str, float, dict]],
        history: Optional[List[dict]] = None,
    ) -> List[dict]:
        """Build the message list for the LLM."""
        messages: List[dict] = [{"role": "system", "content": SYSTEM_PROMPT}]

        # Add conversation history
        if history:
            for msg in history[-6:]:  # last 3 exchanges
                messages.append({"role": msg["role"], "content": msg["content"]})

        # Build context string
        if context_chunks:
            context_parts = []
            for i, (text, score, meta) in enumerate(context_chunks, 1):
                source = meta.get("filename", f"Document {i}")
                context_parts.append(f"[{i}] Source: {source}\n{text}")
            context = "\n\n---\n\n".join(context_parts)

            user_message = (
                f"Context from your documents:\n\n{context}\n\n"
                f"Question: {query}"
            )
        else:
            user_message = (
                f"No relevant documents found in the knowledge base.\n\n"
                f"Question: {query}"
            )

        messages.append({"role": "user", "content": user_message})
        return messages

    async def generate(
        self,
        query: str,
        context_chunks: List[tuple[str, float, dict]],
        history: Optional[List[dict]] = None,
    ) -> str:
        """Generate a response synchronously (collects full response)."""
        chunks = []
        async for chunk in self.generate_stream(query, context_chunks, history):
            chunks.append(chunk)
        return "".join(chunks)

    async def generate_stream(
        self,
        query: str,
        context_chunks: List[tuple[str, float, dict]],
        history: Optional[List[dict]] = None,
    ) -> AsyncGenerator[str, None]:
        """Stream response tokens from Ollama."""
        messages = self._build_prompt(query, context_chunks, history)

        payload = {
            "model": self.model,
            "messages": messages,
            "stream": True,
            "options": {
                "num_ctx": settings.max_context_length,
                "temperature": 0.7,
                "top_p": 0.9,
            },
        }

        logger.debug(
            "Sending request to Ollama",
            model=self.model,
            messages_count=len(messages),
            context_chunks=len(context_chunks),
        )

        async with httpx.AsyncClient(timeout=self.timeout) as client:
            try:
                async with client.stream(
                    "POST",
                    f"{self.base_url}/api/chat",
                    json=payload,
                ) as response:
                    response.raise_for_status()
                    async for line in response.aiter_lines():
                        if line.strip():
                            try:
                                data = json.loads(line)
                                if "message" in data and "content" in data["message"]:
                                    yield data["message"]["content"]
                                if data.get("done"):
                                    break
                            except json.JSONDecodeError:
                                continue
            except httpx.HTTPError as e:
                logger.error("LLM request failed", error=str(e))
                raise RuntimeError(f"LLM request failed: {e}") from e

    async def check_health(self) -> bool:
        """Check if Ollama is reachable and the model is available."""
        try:
            async with httpx.AsyncClient(timeout=10.0) as client:
                response = await client.get(f"{self.base_url}/api/tags")
                response.raise_for_status()
                models = response.json().get("models", [])
                model_names = [m["name"] for m in models]
                available = any(self.model in name for name in model_names)
                logger.info(
                    "LLM health check",
                    model=self.model,
                    available=available,
                    all_models=model_names,
                )
                return available
        except Exception as e:
            logger.error("LLM health check failed", error=str(e))
            return False

    async def list_models(self) -> List[str]:
        """List available Ollama models."""
        async with httpx.AsyncClient(timeout=10.0) as client:
            response = await client.get(f"{self.base_url}/api/tags")
            response.raise_for_status()
            return [m["name"] for m in response.json().get("models", [])]
