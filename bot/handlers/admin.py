"""Admin command handlers."""
from __future__ import annotations

import structlog
from aiogram import F, Router
from aiogram.filters import Command
from aiogram.types import CallbackQuery, Message

from bot.db import AsyncSessionLocal
from bot.db.crud import get_all_users, get_global_stats
from bot.db.models import User
from bot.keyboards.inline import admin_panel_keyboard
from bot.services.vector_store import VectorStoreService

logger = structlog.get_logger(__name__)
router = Router()


def admin_only(handler):
    """Decorator to restrict handlers to admins."""
    async def wrapper(event, **kwargs):
        db_user: User = kwargs.get("db_user")
        is_admin: bool = kwargs.get("is_admin", False)
        if not is_admin:
            if isinstance(event, Message):
                await event.answer("🚫 Admin only command.")
            elif isinstance(event, CallbackQuery):
                await event.answer("🚫 Admin only.", show_alert=True)
            return
        return await handler(event, **kwargs)
    return wrapper


@router.message(Command("admin"))
async def cmd_admin(message: Message, is_admin: bool) -> None:
    """Show admin panel."""
    if not is_admin:
        await message.answer("🚫 You don't have admin access.")
        return

    await message.answer(
        "🛠 <b>Admin Panel</b>\n\nSelect an action:",
        reply_markup=admin_panel_keyboard(),
    )


@router.message(Command("stats"))
async def cmd_stats_admin(message: Message, is_admin: bool) -> None:
    """Global stats for admins."""
    if not is_admin:
        await message.answer("🚫 Admin only.")
        return

    async with AsyncSessionLocal() as session:
        stats = await get_global_stats(session)

    await message.answer(
        "📊 <b>Global Statistics</b>\n\n"
        f"👥 Total users: <b>{stats['total_users']}</b>\n"
        f"📄 Total documents: <b>{stats['total_documents']}</b>\n"
        f"❓ Total queries: <b>{stats['total_queries']}</b>\n"
        f"🧩 Total chunks: <b>{stats['total_chunks']}</b>"
    )


@router.message(Command("users"))
async def cmd_users(message: Message, is_admin: bool) -> None:
    """List users for admins."""
    if not is_admin:
        await message.answer("🚫 Admin only.")
        return

    async with AsyncSessionLocal() as session:
        users = await get_all_users(session, limit=20)

    if not users:
        await message.answer("No users yet.")
        return

    lines = [f"👥 <b>Users ({len(users)})</b>\n"]
    for u in users:
        status = "🔴" if u.is_banned else ("⭐" if u.is_admin else "🟢")
        name = u.username or f"{u.first_name} {u.last_name or ''}".strip() or str(u.telegram_id)
        lines.append(
            f"{status} <code>{u.telegram_id}</code> @{name}\n"
            f"   Q:{u.total_queries} D:{u.total_documents} joined:{u.created_at.strftime('%Y-%m-%d')}"
        )

    await message.answer("\n".join(lines))


@router.message(Command("clear_db"))
async def cmd_clear_db(
    message: Message,
    is_admin: bool,
    vector_store: VectorStoreService,
) -> None:
    """Clear entire vector store — admin only."""
    if not is_admin:
        await message.answer("🚫 Admin only.")
        return

    stats = await vector_store.get_collection_stats()
    total = stats.get("total_documents", 0)

    await message.answer(
        f"⚠️ This will delete ALL {total} chunks from the vector store.\n"
        "Reply with 'CONFIRM' to proceed."
    )


@router.callback_query(F.data == "admin_stats")
async def cb_admin_stats(query: CallbackQuery, is_admin: bool) -> None:
    """Admin stats callback."""
    if not is_admin:
        await query.answer("🚫 Admin only", show_alert=True)
        return

    await query.answer()
    async with AsyncSessionLocal() as session:
        stats = await get_global_stats(session)

    if query.message:
        await query.message.answer(
            "📊 <b>Global Statistics</b>\n\n"
            f"👥 Total users: <b>{stats['total_users']}</b>\n"
            f"📄 Total documents: <b>{stats['total_documents']}</b>\n"
            f"❓ Total queries: <b>{stats['total_queries']}</b>\n"
            f"🧩 Total chunks: <b>{stats['total_chunks']}</b>"
        )


@router.callback_query(F.data == "admin_users")
async def cb_admin_users(query: CallbackQuery, is_admin: bool) -> None:
    """Admin users list callback."""
    if not is_admin:
        await query.answer("🚫 Admin only", show_alert=True)
        return

    await query.answer()
    async with AsyncSessionLocal() as session:
        users = await get_all_users(session, limit=10)

    lines = [f"👥 <b>Recent Users ({len(users)})</b>\n"]
    for u in users:
        status = "🔴" if u.is_banned else ("⭐" if u.is_admin else "🟢")
        lines.append(f"{status} {u.telegram_id} — Q:{u.total_queries}")

    if query.message:
        await query.message.answer("\n".join(lines))
