"""Configuration management using pydantic-settings."""
from __future__ import annotations

from pathlib import Path
from typing import List

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    """Application settings loaded from environment variables."""

    # Telegram
    bot_token: str = Field(..., description="Telegram Bot API token")
    admin_ids: List[int] = Field(default_factory=list, description="Admin user IDs")

    # Ollama
    ollama_base_url: str = Field(default="http://localhost:11434", description="Ollama base URL")
    ollama_model: str = Field(default="llama3", description="Ollama model name")
    ollama_embed_model: str = Field(default="nomic-embed-text", description="Embedding model")

    # ChromaDB
    chroma_host: str = Field(default="localhost", description="ChromaDB host")
    chroma_port: int = Field(default=8000, description="ChromaDB port")
    chroma_collection: str = Field(default="documents", description="Collection name")

    # Database
    database_url: str = Field(
        default="sqlite+aiosqlite:///./data/bot.db",
        description="SQLAlchemy database URL",
    )

    # RAG settings
    chunk_size: int = Field(default=500, description="Document chunk size in tokens")
    chunk_overlap: int = Field(default=50, description="Chunk overlap in tokens")
    retrieval_top_k: int = Field(default=5, description="Number of chunks to retrieve")
    max_context_length: int = Field(default=4096, description="Max LLM context length")

    # Throttling
    throttle_rate: float = Field(default=1.0, description="Requests per second per user")
    throttle_period: float = Field(default=60.0, description="Throttle window in seconds")
    max_requests_per_window: int = Field(default=20, description="Max requests per window")

    # Files
    upload_dir: Path = Field(default=Path("./data/uploads"), description="Upload directory")
    max_file_size_mb: float = Field(default=20.0, description="Max upload file size in MB")
    allowed_extensions: List[str] = Field(
        default_factory=lambda: [".pdf", ".txt", ".md", ".docx"],
        description="Allowed file extensions",
    )

    # Logging
    log_level: str = Field(default="INFO", description="Log level")
    log_json: bool = Field(default=False, description="Output logs in JSON format")

    @field_validator("admin_ids", mode="before")
    @classmethod
    def parse_admin_ids(cls, v: str | List[int]) -> List[int]:
        """Parse admin IDs from comma-separated string."""
        if isinstance(v, str):
            return [int(x.strip()) for x in v.split(",") if x.strip()]
        return v

    @field_validator("allowed_extensions", mode="before")
    @classmethod
    def parse_extensions(cls, v: str | List[str]) -> List[str]:
        """Parse extensions from comma-separated string."""
        if isinstance(v, str):
            return [x.strip() for x in v.split(",") if x.strip()]
        return v

    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"


settings = Settings()
