"""Authentication middleware - creates/updates user records."""
from __future__ import annotations

from typing import Any, Awaitable, Callable, Dict

import structlog
from aiogram import BaseMiddleware
from aiogram.types import Message, TelegramObject, Update

from bot.config import settings
from bot.db import AsyncSessionLocal
from bot.db.crud import get_or_create_user

logger = structlog.get_logger(__name__)


class AuthMiddleware(BaseMiddleware):
    """Middleware that authenticates users and injects DB user into handler data."""

    async def __call__(
        self,
        handler: Callable[[TelegramObject, Dict[str, Any]], Awaitable[Any]],
        event: TelegramObject,
        data: Dict[str, Any],
    ) -> Any:
        # Extract user from event
        user = data.get("event_from_user")
        if user is None:
            return await handler(event, data)

        telegram_id = user.id
        is_admin = telegram_id in settings.admin_ids

        async with AsyncSessionLocal() as session:
            db_user, created = await get_or_create_user(
                session=session,
                telegram_id=telegram_id,
                username=user.username,
                first_name=user.first_name,
                last_name=user.last_name,
                is_admin=is_admin,
            )
            await session.commit()

            if db_user.is_banned:
                logger.warning("Banned user attempted access", telegram_id=telegram_id)
                if isinstance(event, Message):
                    await event.answer("❌ You have been banned from using this bot.")
                return

            if created:
                logger.info("New user registered", telegram_id=telegram_id, username=user.username)

            data["db_user"] = db_user
            data["is_admin"] = db_user.is_admin
            data["session"] = session

        return await handler(event, data)
