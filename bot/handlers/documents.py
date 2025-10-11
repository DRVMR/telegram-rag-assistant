"""Document upload and management handlers."""
from __future__ import annotations

import json
import tempfile
from pathlib import Path

import structlog
from aiogram import Bot, F, Router
from aiogram.filters import Command
from aiogram.types import CallbackQuery, Document, Message

from bot.config import settings
from bot.db import AsyncSessionLocal
from bot.db.crud import (
    create_document,
    get_user_documents,
    mark_document_processed,
)
from bot.db.models import User
from bot.keyboards.inline import document_actions_keyboard
from bot.services.rag import RAGPipeline
from bot.services.vector_store import VectorStoreService

logger = structlog.get_logger(__name__)
router = Router()


SUPPORTED_MIME_TYPES = {
    "application/pdf": ".pdf",
    "text/plain": ".txt",
    "text/markdown": ".md",
    "application/octet-stream": ".bin",
}


@router.message(Command("upload"))
async def cmd_upload(message: Message) -> None:
    """Prompt user to upload a document."""
    await message.answer(
        "📄 <b>Upload a Document</b>\n\n"
        "Send me a file in one of these formats:\n"
        "• PDF (.pdf)\n"
        "• Text (.txt)\n"
        "• Markdown (.md)\n\n"
        f"Max file size: {settings.max_file_size_mb:.0f} MB"
    )


@router.message(F.document)
async def handle_document_upload(
    message: Message,
    bot: Bot,
    db_user: User,
    vector_store: VectorStoreService,
) -> None:
    """Handle document file uploads."""
    doc: Document = message.document  # type: ignore[assignment]

    # Validate file size
    max_bytes = int(settings.max_file_size_mb * 1024 * 1024)
    if doc.file_size and doc.file_size > max_bytes:
        await message.answer(
            f"❌ File too large. Maximum size is {settings.max_file_size_mb:.0f} MB.\n"
            f"Your file: {doc.file_size / 1024 / 1024:.1f} MB"
        )
        return

    # Validate file extension
    filename = doc.file_name or "unknown"
    suffix = Path(filename).suffix.lower()
    if suffix not in settings.allowed_extensions:
        await message.answer(
            f"❌ Unsupported file type: <code>{suffix}</code>\n"
            f"Supported: {', '.join(settings.allowed_extensions)}"
        )
        return

    status_msg = await message.answer("⬇️ Downloading document...")

    try:
        # Download file
        settings.upload_dir.mkdir(parents=True, exist_ok=True)
        file_info = await bot.get_file(doc.file_id)
        
        user_dir = settings.upload_dir / str(db_user.telegram_id)
        user_dir.mkdir(parents=True, exist_ok=True)
        
        local_path = user_dir / filename
        await bot.download_file(file_info.file_path, destination=str(local_path))

        await status_msg.edit_text("📝 Processing document...")

        # Create DB record
        async with AsyncSessionLocal() as session:
            db_doc = await create_document(
                session=session,
                user_id=db_user.id,
                filename=filename,
                file_path=str(local_path),
                file_size=doc.file_size or 0,
                mime_type=doc.mime_type or "application/octet-stream",
            )
            await session.commit()
            doc_id = db_doc.id

        # Ingest into RAG pipeline
        await status_msg.edit_text("🧠 Embedding document chunks...")
        rag = RAGPipeline(vector_store=vector_store)
        chunk_count, chroma_ids = await rag.ingest_document(
            file_path=local_path,
            user_id=db_user.telegram_id,
            filename=filename,
        )

        # Update DB record
        async with AsyncSessionLocal() as session:
            await mark_document_processed(
                session=session,
                doc_id=doc_id,
                chunk_count=chunk_count,
                chroma_ids=json.dumps(chroma_ids),
            )
            await session.commit()

        await status_msg.edit_text(
            f"✅ <b>Document processed!</b>\n\n"
            f"📄 File: <code>{filename}</code>\n"
            f"📊 Chunks created: <b>{chunk_count}</b>\n\n"
            f"You can now ask questions about this document using /ask"
        )

        logger.info(
            "Document ingested",
            user_id=db_user.telegram_id,
            filename=filename,
            chunk_count=chunk_count,
        )

    except Exception as e:
        logger.error(
            "Document upload failed",
            error=str(e),
            user_id=db_user.telegram_id,
            filename=filename,
        )
        await status_msg.edit_text(
            f"❌ Failed to process document: {str(e)[:200]}\n\n"
            "Please try again or contact support."
        )


@router.message(Command("clear"))
async def cmd_clear(message: Message) -> None:
    """Show confirmation for clearing data."""
    from bot.keyboards.inline import confirm_clear_keyboard
    await message.answer(
        "⚠️ <b>Clear Your Data</b>\n\n"
        "This will delete:\n"
        "• All your uploaded documents\n"
        "• Your chat history\n"
        "• All embeddings in the vector store\n\n"
        "Are you sure?",
        reply_markup=confirm_clear_keyboard(),
    )


@router.callback_query(F.data == "confirm_clear")
async def cb_confirm_clear(
    query: CallbackQuery,
    db_user: User,
    vector_store: VectorStoreService,
) -> None:
    """Delete all user data."""
    await query.answer("Clearing your data...")
    if query.message:
        await query.message.edit_text("🗑️ Clearing your data...")

    try:
        deleted_count = await vector_store.delete_by_user(db_user.telegram_id)
        if query.message:
            await query.message.edit_text(
                f"✅ Done! Deleted {deleted_count} document chunks.\n"
                "Upload new documents with /upload"
            )
    except Exception as e:
        logger.error("Clear data failed", error=str(e))
        if query.message:
            await query.message.edit_text(f"❌ Failed to clear data: {str(e)[:100]}")


@router.callback_query(F.data == "cancel_clear")
async def cb_cancel_clear(query: CallbackQuery) -> None:
    await query.answer("Cancelled.")
    if query.message:
        await query.message.edit_text("✅ Operation cancelled.")


@router.callback_query(F.data == "my_docs")
async def cb_my_docs(query: CallbackQuery, db_user: User) -> None:
    """List user's documents."""
    await query.answer()
    async with AsyncSessionLocal() as session:
        docs = await get_user_documents(session, db_user.id)

    if not docs:
        if query.message:
            await query.message.answer(
                "📭 You haven't uploaded any documents yet.\n"
                "Use /upload to get started."
            )
        return

    text_parts = [f"📚 <b>Your Documents ({len(docs)})</b>\n"]
    for i, doc in enumerate(docs[:10], 1):
        status = "✅" if doc.processed else "⏳"
        text_parts.append(
            f"{i}. {status} <code>{doc.filename}</code>\n"
            f"   {doc.chunk_count} chunks • {doc.file_size // 1024} KB"
        )

    if query.message:
        await query.message.answer("\n".join(text_parts))
