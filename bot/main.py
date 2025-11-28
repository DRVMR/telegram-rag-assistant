"""Main entry point for the Telegram RAG Assistant bot."""
from __future__ import annotations

import asyncio
import sys
from pathlib import Path

import structlog
from aiogram import Bot, Dispatcher
from aiogram.client.default import DefaultBotProperties
from aiogram.enums import ParseMode
from aiogram.fsm.storage.memory import MemoryStorage

from bot.config import settings
from bot.db.models import Base
from bot.db import engine
from bot.handlers import admin, documents, messages
from bot.middlewares.auth import AuthMiddleware
from bot.middlewares.throttling import ThrottlingMiddleware
from bot.services.vector_store import VectorStoreService

logger = structlog.get_logger(__name__)


async def on_startup(bot: Bot, vector_store: VectorStoreService) -> None:
    """Initialize services on bot startup."""
    # Create upload directory
    settings.upload_dir.mkdir(parents=True, exist_ok=True)

    # Create DB tables
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    logger.info("Database tables created")

    # Initialize ChromaDB collection
    await vector_store.init_collection()
    logger.info("Vector store initialized")

    # Set bot commands
    from aiogram.types import BotCommand
    commands = [
        BotCommand(command="start", description="Start the bot"),
        BotCommand(command="help", description="Show help"),
        BotCommand(command="upload", description="Upload a document"),
        BotCommand(command="ask", description="Ask a question"),
        BotCommand(command="clear", description="Clear your documents"),
        BotCommand(command="stats", description="Your usage stats"),
    ]
    await bot.set_my_commands(commands)
    logger.info("Bot commands set")

    me = await bot.get_me()
    logger.info("Bot started", username=me.username, bot_id=me.id)


async def on_shutdown(bot: Bot) -> None:
    """Cleanup on bot shutdown."""
    await bot.session.close()
    logger.info("Bot stopped")


async def main() -> None:
    """Initialize and run the bot."""
    # Configure structured logging
    structlog.configure(
        processors=[
            structlog.contextvars.merge_contextvars,
            structlog.processors.add_log_level,
            structlog.processors.StackInfoRenderer(),
            structlog.dev.set_exc_info,
            structlog.processors.TimeStamper(fmt="iso"),
            structlog.dev.ConsoleRenderer() if not settings.log_json
            else structlog.processors.JSONRenderer(),
        ],
        wrapper_class=structlog.make_filtering_bound_logger(
            getattr(__import__("logging"), settings.log_level)
        ),
        context_class=dict,
        logger_factory=structlog.PrintLoggerFactory(),
    )

    logger.info("Starting Telegram RAG Assistant", version="1.0.0")

    # Initialize services
    vector_store = VectorStoreService(
        host=settings.chroma_host,
        port=settings.chroma_port,
        collection_name=settings.chroma_collection,
    )

    # Initialize bot and dispatcher
    bot = Bot(
        token=settings.bot_token,
        default=DefaultBotProperties(parse_mode=ParseMode.HTML),
    )
    dp = Dispatcher(storage=MemoryStorage())

    # Register middlewares
    dp.message.middleware(AuthMiddleware())
    dp.message.middleware(ThrottlingMiddleware(
        rate=settings.throttle_rate,
        period=settings.throttle_period,
        max_requests=settings.max_requests_per_window,
    ))
    dp.callback_query.middleware(AuthMiddleware())

    # Register routers
    dp.include_router(admin.router)
    dp.include_router(documents.router)
    dp.include_router(messages.router)

    # Register startup/shutdown
    dp.startup.register(lambda: on_startup(bot, vector_store))
    dp.shutdown.register(lambda: on_shutdown(bot))

    # Start polling
    try:
        await dp.start_polling(
            bot,
            vector_store=vector_store,
            allowed_updates=dp.resolve_used_update_types(),
        )
    finally:
        await bot.session.close()


if __name__ == "__main__":
    asyncio.run(main())
