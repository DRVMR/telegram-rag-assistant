#!/usr/bin/env python3
"""Standalone script to bulk-ingest documents into the vector store."""
from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path

# Add parent to path
sys.path.insert(0, str(Path(__file__).parent.parent))

import structlog
from bot.config import settings
from bot.services.rag import RAGPipeline
from bot.services.vector_store import VectorStoreService

logger = structlog.get_logger(__name__)


async def ingest_directory(directory: Path, user_id: int = 0) -> None:
    """Ingest all supported documents from a directory."""
    vector_store = VectorStoreService()
    await vector_store.init_collection()
    rag = RAGPipeline(vector_store=vector_store)

    files = [
        f for f in directory.rglob("*")
        if f.suffix.lower() in settings.allowed_extensions and f.is_file()
    ]

    if not files:
        logger.info("No supported files found", directory=str(directory))
        return

    logger.info("Starting bulk ingestion", file_count=len(files))
    results = []

    for file_path in files:
        try:
            chunk_count, ids = await rag.ingest_document(
                file_path=file_path,
                user_id=user_id,
                filename=file_path.name,
            )
            results.append({"file": str(file_path), "chunks": chunk_count, "status": "ok"})
            logger.info("Ingested", file=file_path.name, chunks=chunk_count)
        except Exception as e:
            results.append({"file": str(file_path), "error": str(e), "status": "failed"})
            logger.error("Failed to ingest", file=file_path.name, error=str(e))

    # Summary
    successful = [r for r in results if r["status"] == "ok"]
    failed = [r for r in results if r["status"] == "failed"]
    total_chunks = sum(r.get("chunks", 0) for r in successful)

    print(f"\n{'='*50}")
    print(f"Ingestion complete!")
    print(f"  Successful: {len(successful)}/{len(files)}")
    print(f"  Failed: {len(failed)}")
    print(f"  Total chunks: {total_chunks}")
    if failed:
        print(f"\nFailed files:")
        for r in failed:
            print(f"  - {r['file']}: {r['error']}")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Bulk ingest documents into RAG vector store")
    parser.add_argument("directory", type=Path, help="Directory containing documents")
    parser.add_argument("--user-id", type=int, default=0, help="User ID to associate documents with")
    args = parser.parse_args()

    if not args.directory.exists():
        print(f"Error: Directory {args.directory} does not exist")
        sys.exit(1)

    asyncio.run(ingest_directory(args.directory, args.user_id))
