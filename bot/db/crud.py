"""CRUD operations for database models."""
from __future__ import annotations

import uuid
from datetime import datetime, timezone
from typing import List, Optional

import structlog
from sqlalchemy import func, select, update
from sqlalchemy.ext.asyncio import AsyncSession

from bot.db.models import ChatSession, Document, Message, QueryLog, User

logger = structlog.get_logger(__name__)


# ── User operations ────────────────────────────────────────────────────────────

async def get_or_create_user(
    session: AsyncSession,
    telegram_id: int,
    username: Optional[str] = None,
    first_name: Optional[str] = None,
    last_name: Optional[str] = None,
    is_admin: bool = False,
) -> tuple[User, bool]:
    """Get existing user or create a new one. Returns (user, created)."""
    result = await session.execute(
        select(User).where(User.telegram_id == telegram_id)
    )
    user = result.scalar_one_or_none()

    if user is None:
        user = User(
            telegram_id=telegram_id,
            username=username,
            first_name=first_name,
            last_name=last_name,
            is_admin=is_admin,
        )
        session.add(user)
        await session.flush()
        logger.info("New user created", telegram_id=telegram_id, username=username)
        return user, True

    # Update user info
    user.username = username
    user.first_name = first_name
    user.last_name = last_name
    user.last_active_at = datetime.now(timezone.utc)
    await session.flush()
    return user, False


async def get_user_by_telegram_id(session: AsyncSession, telegram_id: int) -> Optional[User]:
    """Fetch a user by Telegram ID."""
    result = await session.execute(
        select(User).where(User.telegram_id == telegram_id)
    )
    return result.scalar_one_or_none()


async def get_all_users(session: AsyncSession, limit: int = 100, offset: int = 0) -> List[User]:
    """List all users with pagination."""
    result = await session.execute(
        select(User).order_by(User.created_at.desc()).limit(limit).offset(offset)
    )
    return list(result.scalars().all())


async def increment_user_queries(session: AsyncSession, telegram_id: int) -> None:
    """Increment the query counter for a user."""
    await session.execute(
        update(User)
        .where(User.telegram_id == telegram_id)
        .values(
            total_queries=User.total_queries + 1,
            last_active_at=datetime.now(timezone.utc),
        )
    )


async def ban_user(session: AsyncSession, telegram_id: int, banned: bool = True) -> bool:
    """Ban or unban a user."""
    result = await session.execute(
        update(User)
        .where(User.telegram_id == telegram_id)
        .values(is_banned=banned)
        .returning(User.id)
    )
    return result.scalar_one_or_none() is not None


# ── Session operations ─────────────────────────────────────────────────────────

async def create_chat_session(session: AsyncSession, user_id: int) -> ChatSession:
    """Create a new chat session for a user."""
    chat_session = ChatSession(
        user_id=user_id,
        session_id=str(uuid.uuid4()),
    )
    session.add(chat_session)
    await session.flush()
    return chat_session


async def get_active_session(session: AsyncSession, user_id: int) -> Optional[ChatSession]:
    """Get the active chat session for a user."""
    result = await session.execute(
        select(ChatSession)
        .where(ChatSession.user_id == user_id, ChatSession.is_active == True)
        .order_by(ChatSession.created_at.desc())
    )
    return result.scalar_one_or_none()


async def add_message_to_session(
    session: AsyncSession,
    chat_session_id: int,
    role: str,
    content: str,
    tokens_used: Optional[int] = None,
    retrieval_score: Optional[float] = None,
) -> Message:
    """Add a message to a chat session."""
    message = Message(
        session_id=chat_session_id,
        role=role,
        content=content,
        tokens_used=tokens_used,
        retrieval_score=retrieval_score,
    )
    session.add(message)

    await session.execute(
        update(ChatSession)
        .where(ChatSession.id == chat_session_id)
        .values(
            message_count=ChatSession.message_count + 1,
            updated_at=datetime.now(timezone.utc),
        )
    )
    await session.flush()
    return message


async def get_session_history(
    session: AsyncSession, chat_session_id: int, limit: int = 10
) -> List[Message]:
    """Get recent messages from a chat session."""
    result = await session.execute(
        select(Message)
        .where(Message.session_id == chat_session_id)
        .order_by(Message.created_at.desc())
        .limit(limit)
    )
    messages = list(result.scalars().all())
    return list(reversed(messages))


# ── Document operations ────────────────────────────────────────────────────────

async def create_document(
    session: AsyncSession,
    user_id: int,
    filename: str,
    file_path: str,
    file_size: int,
    mime_type: str,
) -> Document:
    """Create a document record."""
    doc = Document(
        user_id=user_id,
        filename=filename,
        file_path=file_path,
        file_size=file_size,
        mime_type=mime_type,
    )
    session.add(doc)
    await session.flush()
    return doc


async def mark_document_processed(
    session: AsyncSession,
    doc_id: int,
    chunk_count: int,
    chroma_ids: str,
) -> None:
    """Mark a document as processed with its chunk IDs."""
    await session.execute(
        update(Document)
        .where(Document.id == doc_id)
        .values(processed=True, chunk_count=chunk_count, chroma_ids=chroma_ids)
    )

    # Update user document counter
    result = await session.execute(select(Document.user_id).where(Document.id == doc_id))
    user_id = result.scalar_one_or_none()
    if user_id:
        await session.execute(
            update(User).where(User.id == user_id).values(
                total_documents=User.total_documents + 1
            )
        )


async def get_user_documents(session: AsyncSession, user_id: int) -> List[Document]:
    """Get all documents for a user."""
    result = await session.execute(
        select(Document)
        .where(Document.user_id == user_id)
        .order_by(Document.uploaded_at.desc())
    )
    return list(result.scalars().all())


# ── Statistics ────────────────────────────────────────────────────────────────

async def log_query(
    session: AsyncSession,
    user_telegram_id: int,
    query_text: str,
    response_text: Optional[str] = None,
    chunks_retrieved: int = 0,
    response_time_ms: Optional[int] = None,
    model_used: Optional[str] = None,
    error: Optional[str] = None,
) -> QueryLog:
    """Log a RAG query for monitoring."""
    log = QueryLog(
        user_telegram_id=user_telegram_id,
        query_text=query_text,
        response_text=response_text,
        chunks_retrieved=chunks_retrieved,
        response_time_ms=response_time_ms,
        model_used=model_used,
        error=error,
    )
    session.add(log)
    await session.flush()
    return log


async def get_global_stats(session: AsyncSession) -> dict:
    """Get global bot statistics."""
    total_users = await session.execute(select(func.count(User.id)))
    total_docs = await session.execute(select(func.count(Document.id)))
    total_queries = await session.execute(select(func.sum(User.total_queries)))
    total_chunks = await session.execute(select(func.sum(Document.chunk_count)))

    return {
        "total_users": total_users.scalar() or 0,
        "total_documents": total_docs.scalar() or 0,
        "total_queries": total_queries.scalar() or 0,
        "total_chunks": total_chunks.scalar() or 0,
    }
