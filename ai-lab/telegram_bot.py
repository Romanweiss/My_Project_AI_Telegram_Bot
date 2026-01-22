# telegram_bot.py (InlineKeyboard)
import os
import re
import asyncio
import time
import requests
from dotenv import load_dotenv

from telegram import Update
from telegram.constants import ChatAction
from telegram.ext import (
    Application,
    CommandHandler,
    MessageHandler,
    ContextTypes,
    CallbackQueryHandler,
    filters,
)
from telegram import InlineKeyboardButton, InlineKeyboardMarkup

load_dotenv()

BOT_TOKEN = os.getenv("BOT_TOKEN")
API_URL = os.getenv("API_URL", "http://127.0.0.1:8000")

# --- Режимы ---
MODE_SHORT = "short"
MODE_DEFAULT = "default"
MODE_FULL = "full"  # логический: на API уйдет response_mode="default" + больше num_predict

# chat_id -> mode
CHAT_MODE: dict[int, str] = {}

TELEGRAM_SAFE_LIMIT = 3500  # запас до 4096


# -------------------------
# Inline keyboard
# -------------------------
def mode_label(mode: str) -> str:
    return {
        MODE_SHORT: "⚡ Короткий",
        MODE_DEFAULT: "🧠 Обычный",
        MODE_FULL: "📜 Полный",
    }.get(mode, mode)


def build_inline_kb(current_mode: str) -> InlineKeyboardMarkup:
    # отметим активный режим точкой
    def b(text, cb):
        return InlineKeyboardButton(text, callback_data=cb)

    short = "⚡ Короткий" + (" ✅" if current_mode == MODE_SHORT else "")
    dflt = "🧠 Обычный" + (" ✅" if current_mode == MODE_DEFAULT else "")
    full = "📜 Полный" + (" ✅" if current_mode == MODE_FULL else "")

    kb = [
        [b(short, "mode:short"), b(dflt, "mode:default"), b(full, "mode:full")],
        [b("🔄 Сброс", "action:reset"), b("ℹ️ Помощь", "action:help")],
    ]
    return InlineKeyboardMarkup(kb)


# -------------------------
# Helpers
# -------------------------
def get_mode(chat_id: int) -> str:
    return CHAT_MODE.get(chat_id, MODE_DEFAULT)


def set_mode(chat_id: int, mode: str) -> None:
    CHAT_MODE[chat_id] = mode


def looks_like_list_request(text: str) -> bool:
    t = (text or "").lower()
    if re.search(r"\b(10|20|30|1-10|1–10|топ)\b", t):
        return True
    keywords = ["список", "пунк", "перечис", "таблиц", "шаг", "инструкц", "по пунктам"]
    return any(k in t for k in keywords)


def chunk_text_safe(text: str, limit: int = TELEGRAM_SAFE_LIMIT) -> list[str]:
    text = (text or "").strip()
    if not text:
        return []

    chunks: list[str] = []
    cur = ""

    def push():
        nonlocal cur
        c = cur.strip()
        if c:
            chunks.append(c)
        cur = ""

    parts = text.split("\n\n")
    for p in parts:
        p = p.strip()
        if not p:
            continue
        block = p + "\n\n"

        if len(cur) + len(block) <= limit:
            cur += block
            continue

        push()

        if len(block) > limit:
            lines = block.splitlines(True)
            for ln in lines:
                if len(cur) + len(ln) <= limit:
                    cur += ln
                else:
                    push()
                    if len(ln) > limit:
                        for i in range(0, len(ln), limit):
                            chunks.append(ln[i : i + limit].strip())
                    else:
                        cur = ln
            push()
        else:
            cur = block

    push()
    return chunks


async def send_long(update: Update, text: str, mode: str) -> None:
    parts = chunk_text_safe(text, limit=TELEGRAM_SAFE_LIMIT)
    if not parts:
        await update.message.reply_text("Пустой ответ 🤷", reply_markup=build_inline_kb(mode))
        return

    # Пишем "typing…" пока шлем куски
    try:
        await update.effective_chat.send_action(ChatAction.TYPING)
    except Exception:
        pass

    for i, part in enumerate(parts):
        try:
            # Кнопки даём на последнем куске (чтобы не спамить кнопками в каждом сообщении)
            reply_kb = build_inline_kb(mode) if i == len(parts) - 1 else None
            await update.message.reply_text(part, reply_markup=reply_kb)
            await asyncio.sleep(0.15)
        except Exception:
            # fallback: мельче
            tiny = part
            step = 1200
            for j in range(0, len(tiny), step):
                reply_kb = build_inline_kb(mode) if (i == len(parts) - 1 and j + step >= len(tiny)) else None
                await update.message.reply_text(tiny[j : j + step], reply_markup=reply_kb)
                await asyncio.sleep(0.2)


def build_request_body(chat_id: int, text: str, mode: str) -> dict:
    text = text or ""
    listy = looks_like_list_request(text)

    if mode == MODE_SHORT:
        response_mode = "short"
        num_predict = 256 if listy else 160
        temperature = 0.7
    elif mode == MODE_FULL:
        response_mode = "default"
        num_predict = 1800 if listy else 1400
        temperature = 0.9
    else:
        response_mode = "default"
        num_predict = 900 if listy else 650
        temperature = 0.85

    return {
        "session_id": str(chat_id),
        "chat_id": chat_id,
        "user_id": None,       # заполним ниже в on_user_text (лучше там)
        "username": None,      # заполним ниже в on_user_text
        "response_mode": response_mode,
        "messages": [{"role": "user", "content": text}],
        "temperature": temperature,
        "top_p": 0.95,
        "num_predict": num_predict
    }


HELP_TEXT = (
    "RWSS AI 🤖\n\n"
    "Выбор режима:\n"
    "⚡ Короткий — 1–3 предложения\n"
    "🧠 Обычный — нормальный ответ\n"
    "📜 Полный — максимально подробно (может быть несколькими сообщениями)\n\n"
    "Команды (если удобнее руками):\n"
    "/short /default /full\n"
    "/reset\n"
    "/help\n"
)


# -------------------------
# Commands
# -------------------------
async def start_cmd(update: Update, context: ContextTypes.DEFAULT_TYPE):
    chat_id = update.effective_chat.id
    if chat_id not in CHAT_MODE:
        set_mode(chat_id, MODE_DEFAULT)

    mode = get_mode(chat_id)
    await update.message.reply_text(
        "Привет! Выбирай режим кнопками под сообщением 🙂",
        reply_markup=build_inline_kb(mode),
    )


async def help_cmd(update: Update, context: ContextTypes.DEFAULT_TYPE):
    mode = get_mode(update.effective_chat.id)
    await update.message.reply_text(HELP_TEXT, reply_markup=build_inline_kb(mode))


async def reset_cmd(update: Update, context: ContextTypes.DEFAULT_TYPE):
    chat_id = update.effective_chat.id
    try:
        requests.delete(f"{API_URL}/sessions/{chat_id}", timeout=30)
    except Exception:
        pass
    mode = get_mode(chat_id)
    await update.message.reply_text("Сессия сброшена ✅", reply_markup=build_inline_kb(mode))


async def short_cmd(update: Update, context: ContextTypes.DEFAULT_TYPE):
    chat_id = update.effective_chat.id
    set_mode(chat_id, MODE_SHORT)
    await update.message.reply_text(f"Режим: {mode_label(MODE_SHORT)}", reply_markup=build_inline_kb(MODE_SHORT))


async def default_cmd(update: Update, context: ContextTypes.DEFAULT_TYPE):
    chat_id = update.effective_chat.id
    set_mode(chat_id, MODE_DEFAULT)
    await update.message.reply_text(f"Режим: {mode_label(MODE_DEFAULT)}", reply_markup=build_inline_kb(MODE_DEFAULT))


async def full_cmd(update: Update, context: ContextTypes.DEFAULT_TYPE):
    chat_id = update.effective_chat.id
    set_mode(chat_id, MODE_FULL)
    await update.message.reply_text(f"Режим: {mode_label(MODE_FULL)}", reply_markup=build_inline_kb(MODE_FULL))


# -------------------------
# Inline callbacks
# -------------------------
async def on_callback(update: Update, context: ContextTypes.DEFAULT_TYPE):
    query = update.callback_query
    if not query:
        return
    await query.answer()

    chat_id = query.message.chat_id
    data = query.data or ""
    current = get_mode(chat_id)

    if data.startswith("mode:"):
        m = data.split(":", 1)[1].strip()
        if m in ("short", "default", "full"):
            new_mode = {"short": MODE_SHORT, "default": MODE_DEFAULT, "full": MODE_FULL}[m]
            set_mode(chat_id, new_mode)
            # обновим кнопки у сообщения (без спама)
            try:
                await query.edit_message_reply_markup(reply_markup=build_inline_kb(new_mode))
            except Exception:
                pass
            return

    if data == "action:help":
        await query.message.reply_text(HELP_TEXT, reply_markup=build_inline_kb(current))
        return

    if data == "action:reset":
        try:
            requests.delete(f"{API_URL}/sessions/{chat_id}", timeout=30)
        except Exception:
            pass
        await query.message.reply_text("Сессия сброшена ✅", reply_markup=build_inline_kb(get_mode(chat_id)))
        return


# -------------------------
# Main user messages
# -------------------------
async def on_user_text(update: Update, context: ContextTypes.DEFAULT_TYPE):
    chat_id = update.effective_chat.id
    text = update.message.text or ""
    mode = get_mode(chat_id)

    body = build_request_body(chat_id, text, mode)

    body["user_id"] = update.effective_user.id if update.effective_user else None
    body["username"] = update.effective_user.username if update.effective_user else None

    try:
        await update.effective_chat.send_action(ChatAction.TYPING)

        t0 = time.time()
        r = requests.post(f"{API_URL}/chat", json=body, timeout=240)
        r.raise_for_status()
        data = r.json()
        _dt = time.time() - t0

        msg = data["message"]["content"]
        if isinstance(msg, dict):
            out = str(msg.get("answer", msg))
        else:
            out = str(msg)

        out = out.strip() or "Пустой ответ 🤷"

        await send_long(update, out, mode)

    except requests.HTTPError as e:
        await update.message.reply_text(
            f"HTTP error: {e.response.status_code}\n{e.response.text}",
            reply_markup=build_inline_kb(mode),
        )
    except Exception as e:
        await update.message.reply_text(f"Error: {e}", reply_markup=build_inline_kb(mode))


def main():
    if not BOT_TOKEN:
        raise RuntimeError("BOT_TOKEN is not set. Put it into .env")

    app = Application.builder().token(BOT_TOKEN).build()

    app.add_handler(CommandHandler("start", start_cmd))
    app.add_handler(CommandHandler("help", help_cmd))
    app.add_handler(CommandHandler("reset", reset_cmd))

    app.add_handler(CommandHandler("short", short_cmd))
    app.add_handler(CommandHandler("default", default_cmd))
    app.add_handler(CommandHandler("full", full_cmd))

    app.add_handler(CallbackQueryHandler(on_callback))
    app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, on_user_text))

    app.run_polling()


if __name__ == "__main__":
    main()
