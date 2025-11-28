"""Rate limiting middleware to prevent spam."""
from __future__ import annotations

import time
from collections import defaultdict
from typing import Any, Awaitable, Callable, Dict

import structlog
from aiogram import BaseMiddleware
from aiogram.types import Message, TelegramObject

logger = structlog.get_logger(__name__)


class ThrottlingMiddleware(BaseMiddleware):
    """Token bucket rate limiter per user."""

    def __init__(
        self,
        rate: float = 1.0,
        period: float = 60.0,
        max_requests: int = 20,
    ) -> None:
        """
        Args:
            rate: Requests allowed per second.
            period: Time window in seconds.
            max_requests: Max requests per window.
        """
        self.rate = rate
        self.period = period
        self.max_requests = max_requests
        # user_id -> (request_count, window_start)
        self._buckets: Dict[int, tuple[int, float]] = defaultdict(lambda: (0, time.monotonic()))

    def _check_rate_limit(self, user_id: int) -> bool:
        """Returns True if the request is allowed, False if throttled."""
        now = time.monotonic()
        count, window_start = self._buckets[user_id]

        # Reset window if period has passed
        if now - window_start >= self.period:
            self._buckets[user_id] = (1, now)
            return True

        # Increment counter
        count += 1
        self._buckets[user_id] = (count, window_start)

        if count > self.max_requests:
            return False
        return True

    async def __call__(
        self,
        handler: Callable[[TelegramObject, Dict[str, Any]], Awaitable[Any]],
        event: TelegramObject,
        data: Dict[str, Any],
    ) -> Any:
        user = data.get("event_from_user")
        if user is None:
            return await handler(event, data)

        user_id = user.id

        if not self._check_rate_limit(user_id):
            logger.warning("User throttled", user_id=user_id)
            if isinstance(event, Message):
                count, window_start = self._buckets[user_id]
                remaining = self.period - (time.monotonic() - window_start)
                await event.answer(
                    f"⏳ You're sending messages too fast. "
                    f"Please wait {remaining:.0f} seconds.",
                    show_alert=False,
                )
            return None

        return await handler(event, data)
