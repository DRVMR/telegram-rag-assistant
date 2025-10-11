"""Message handlers for RAG Q&A."""
from __future__ import annotations

import time

import structlog
from aiogram import F, Router
from aiogram.filters import Command, CommandStart
from aiogram.fsm.context import FSMContext
from aiogram.fsm.state import State, StatesGroup
from aiogram.types import CallbackQuery, Message

from bot.db import AsyncSessionLocal
from bot.db.crud import (
    add_message_to_session,
    create_chat_session,
    get_active_session,
    get_session_history,
    increment_user_queries,
    log_query,
)
from bot.db.models import User
from bot.keyboards.inline import confirm_clear_keyboard, main_menu_keyboard
from bot.services.rag import RAGPipeline
from bot.services.vector_store import VectorStoreService

logger = structlog.get_logger(__name__)
router = Router()


class QAStates(StatesGroup):
    waiting_for_question = State()


@router.message(CommandStart())
async def cmd_start(message: Message, db_user: User) -> None:
    """Welcome message."""
    name = db_user.first_name or db_user.username or "there"
    await message.answer(
        f"👋 Hello, <b>{name}</b>!\n\n"
        "I'm your <b>RAG Assistant</b> — I can answer questions based on documents you upload.\n\n"
        "📄 <b>How it works:</b>\n"
        "1. Upload a PDF or TXT document\n"
        "2. Ask me anything about it\n"
        "3. I'll find the relevant sections and answer\n\n"
        "Use /help to see all commands.",
        reply_markup=main_menu_keyboard(),
    )


@router.message(Command("help"))
async def cmd_help(message: Message) -> None:
    """Show help."""
    await message.answer(
        "📖 <b>Available Commands</b>\n\n"
        "/start — Show welcome message\n"
        "/upload — Upload a document (PDF, TXT, MD)\n"
        "/ask — Ask a question about your documents\n"
        "/clear — Clear your documents and chat history\n"
        "/stats — View your usage statistics\n"
        "/help — Show this message\n\n"
        "💡 <b>Tips:</b>\n"
        "• Upload multiple documents to build a knowledge base\n"
        "• Ask specific questions for best results\n"
        "• Use /clear to start fresh"
    )


@router.message(Command("ask"))
async def cmd_ask(message: Message, state: FSMContext) -> None:
    """Start Q&A mode."""
    await state.set_state(QAStates.waiting_for_question)
    await message.answer(
        "❓ <b>Ask your question</b>\n\n"
        "Type your question and I'll search through your documents to find an answer.\n\n"
        "Send /cancel to exit."
    )


@router.message(Command("cancel"))
async def cmd_cancel(message: Message, state: FSMContext) -> None:
    """Cancel current operation."""
    await state.clear()
    await message.answer("✅ Cancelled.", reply_markup=main_menu_keyboard())


@router.message(Command("stats"))
async def cmd_stats(message: Message, db_user: User) -> None:
    """Show user statistics."""
    await message.answer(
        f"📊 <b>Your Statistics</b>\n\n"
        f"• Total queries: <b>{db_user.total_queries}</b>\n"
        f"• Documents uploaded: <b>{db_user.total_documents}</b>\n"
        f"• Member since: <b>{db_user.created_at.strftime('%Y-%m-%d')}</b>\n"
        f"• Last active: <b>{db_user.last_active_at.strftime('%Y-%m-%d %H:%M') if db_user.last_active_at else 'Now'}</b>"
    )


@router.message(QAStates.waiting_for_question)
async def handle_question(
    message: Message,
    state: FSMContext,
    db_user: User,
    vector_store: VectorStoreService,
) -> None:
    """Process a user question through the RAG pipeline."""
    query = message.text or ""
    if not query.strip():
        await message.answer("Please type a question.")
        return

    await state.clear()

    # Show thinking indicator
    thinking_msg = await message.answer("🔍 Searching your documents...")

    try:
        async with AsyncSessionLocal() as session:
            # Get or create chat session
            chat_session = await get_active_session(session, db_user.id)
            if chat_session is None:
                chat_session = await create_chat_session(session, db_user.id)

            # Get conversation history
            history_msgs = await get_session_history(session, chat_session.id, limit=10)
            history = [{"role": m.role, "content": m.content} for m in history_msgs]

            # Run RAG pipeline
            rag = RAGPipeline(vector_store=vector_store)
            start = time.monotonic()
            response, chunks_retrieved, elapsed_ms = await rag.query(
                question=query,
                user_id=db_user.telegram_id,
                history=history,
            )
            elapsed_ms = int((time.monotonic() - start) * 1000)

            # Save messages
            await add_message_to_session(session, chat_session.id, "user", query)
            await add_message_to_session(
                session, chat_session.id, "assistant", response,
                retrieval_score=float(chunks_retrieved),
            )

            # Update stats
            await increment_user_queries(session, db_user.telegram_id)

            # Log query
            await log_query(
                session=session,
                user_telegram_id=db_user.telegram_id,
                query_text=query,
                response_text=response,
                chunks_retrieved=chunks_retrieved,
                response_time_ms=elapsed_ms,
                model_used="llama3",
            )
            await session.commit()

        # Delete thinking message and send response
        await thinking_msg.delete()

        footer = f"\n\n<i>📚 {chunks_retrieved} source(s) • {elapsed_ms}ms</i>"
        await message.answer(response + footer)

    except Exception as e:
        logger.error("RAG query failed", error=str(e), user_id=db_user.telegram_id)
        await thinking_msg.edit_text(
            "❌ Sorry, something went wrong while processing your question. "
            "Please try again later."
        )


@router.message(F.text & ~F.text.startswith("/"))
async def handle_free_text(
    message: Message,
    state: FSMContext,
    db_user: User,
    vector_store: VectorStoreService,
) -> None:
    """Handle free-form text as a question."""
    # Treat free text as a question if not in a specific state
    current_state = await state.get_state()
    if current_state is None:
        await handle_question(message, state, db_user, vector_store)


@router.callback_query(F.data == "ask_question")
async def cb_ask_question(query: CallbackQuery, state: FSMContext) -> None:
    await query.answer()
    await state.set_state(QAStates.waiting_for_question)
    if query.message:
        await query.message.answer("❓ Type your question:")


@router.callback_query(F.data == "my_stats")
async def cb_my_stats(query: CallbackQuery, db_user: User) -> None:
    await query.answer()
    if query.message:
        await query.message.answer(
            f"📊 <b>Your Statistics</b>\n\n"
            f"• Total queries: <b>{db_user.total_queries}</b>\n"
            f"• Documents uploaded: <b>{db_user.total_documents}</b>"
        )


@router.callback_query(F.data == "clear_data")
async def cb_clear_data(query: CallbackQuery) -> None:
    await query.answer()
    if query.message:
        await query.message.answer(
            "⚠️ Are you sure you want to delete ALL your documents and chat history?",
            reply_markup=confirm_clear_keyboard(),
        )
