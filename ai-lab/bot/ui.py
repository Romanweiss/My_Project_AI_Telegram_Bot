from telegram import InlineKeyboardButton, InlineKeyboardMarkup

from .config import MODE_SHORT, MODE_DEFAULT, MODE_FULL


def mode_label(mode: str) -> str:
    return {
        MODE_SHORT: "⚡ Короткий",
        MODE_DEFAULT: "🧠 Обычный",
        MODE_FULL: "📜 Полный",
    }.get(mode, mode)


def build_inline_kb(current_mode: str) -> InlineKeyboardMarkup:
    def b(text: str, cb: str):
        return InlineKeyboardButton(text, callback_data=cb)

    short = "⚡ Короткий" + (" ✅" if current_mode == MODE_SHORT else "")
    dflt = "🧠 Обычный" + (" ✅" if current_mode == MODE_DEFAULT else "")
    full = "📜 Полный" + (" ✅" if current_mode == MODE_FULL else "")

    kb = [
        [b(short, "mode:short"), b(dflt, "mode:default"), b(full, "mode:full")],
        [b("🔄 Сброс", "action:reset"), b("ℹ️ Помощь", "action:help")],
    ]
    return InlineKeyboardMarkup(kb)