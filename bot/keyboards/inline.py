"""Inline keyboard factories."""
from __future__ import annotations

from aiogram.types import InlineKeyboardButton, InlineKeyboardMarkup
from aiogram.utils.keyboard import InlineKeyboardBuilder


def main_menu_keyboard() -> InlineKeyboardMarkup:
    """Main menu keyboard."""
    builder = InlineKeyboardBuilder()
    builder.row(
        InlineKeyboardButton(text="📄 Upload Document", callback_data="upload_doc"),
        InlineKeyboardButton(text="❓ Ask Question", callback_data="ask_question"),
    )
    builder.row(
        InlineKeyboardButton(text="📚 My Documents", callback_data="my_docs"),
        InlineKeyboardButton(text="📊 My Stats", callback_data="my_stats"),
    )
    builder.row(
        InlineKeyboardButton(text="🗑️ Clear My Data", callback_data="clear_data"),
        InlineKeyboardButton(text="ℹ️ Help", callback_data="help"),
    )
    return builder.as_markup()


def confirm_clear_keyboard() -> InlineKeyboardMarkup:
    """Confirmation keyboard for clearing data."""
    builder = InlineKeyboardBuilder()
    builder.row(
        InlineKeyboardButton(text="✅ Yes, clear everything", callback_data="confirm_clear"),
        InlineKeyboardButton(text="❌ Cancel", callback_data="cancel_clear"),
    )
    return builder.as_markup()


def admin_panel_keyboard() -> InlineKeyboardMarkup:
    """Admin panel keyboard."""
    builder = InlineKeyboardBuilder()
    builder.row(
        InlineKeyboardButton(text="👥 Users", callback_data="admin_users"),
        InlineKeyboardButton(text="📊 Global Stats", callback_data="admin_stats"),
    )
    builder.row(
        InlineKeyboardButton(text="🗄️ DB Info", callback_data="admin_db"),
        InlineKeyboardButton(text="🔄 Clear All Data", callback_data="admin_clear_all"),
    )
    return builder.as_markup()


def pagination_keyboard(
    current_page: int,
    total_pages: int,
    prefix: str,
) -> InlineKeyboardMarkup:
    """Pagination keyboard."""
    builder = InlineKeyboardBuilder()
    buttons = []

    if current_page > 1:
        buttons.append(
            InlineKeyboardButton(text="◀️ Prev", callback_data=f"{prefix}_page_{current_page - 1}")
        )
    buttons.append(
        InlineKeyboardButton(text=f"{current_page}/{total_pages}", callback_data="noop")
    )
    if current_page < total_pages:
        buttons.append(
            InlineKeyboardButton(text="Next ▶️", callback_data=f"{prefix}_page_{current_page + 1}")
        )

    builder.row(*buttons)
    return builder.as_markup()


def document_actions_keyboard(doc_id: int) -> InlineKeyboardMarkup:
    """Actions for a specific document."""
    builder = InlineKeyboardBuilder()
    builder.row(
        InlineKeyboardButton(text="❓ Ask about this doc", callback_data=f"ask_doc_{doc_id}"),
        InlineKeyboardButton(text="🗑️ Delete", callback_data=f"del_doc_{doc_id}"),
    )
    return builder.as_markup()
