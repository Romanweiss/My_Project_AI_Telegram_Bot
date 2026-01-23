import time
import requests

from telegram import Update
from telegram.constants import ChatAction
from telegram.ext import ContextTypes
from telegram import ReplyKeyboardRemove

from bot.state import get_mode, set_mode

from .config import (
    BOT_TOKEN,
    API_URL,
    MODE_SHORT,
    MODE_DEFAULT,
    MODE_FULL,
)
from .texts import HELP_TEXT, ABOUT_TEXT
from .ui import build_inline_kb, mode_label
from .utils import (
    detect_media_kind,
    wants_media_generation,
    looks_like_list_request,
    send_long,
    safe_content_to_text,
)


def build_request_body(chat_id: int, text: str, mode: str) -> dict:
    text = text or ""
    listy = looks_like_list_request(text)

    if mode == MODE_SHORT:
        response_mode = "short"
        num_predict = 256 if listy else 160
        temperature = 0.7
    elif mode == MODE_FULL:
        response_mode = "full"
        num_predict = 1800 if listy else 1400
        temperature = 0.9
    else:
        response_mode = "default"
        num_predict = 900 if listy else 650
        temperature = 0.85

    return {
        "session_id": str(chat_id),
        "chat_id": chat_id,
        "user_id": None,
        "username": None,
        "response_mode": response_mode,
        "messages": [{"role": "user", "content": text}],
        "temperature": temperature,
        "top_p": 0.95,
        "num_predict": num_predict,
    }


# -------------------------
# Commands
# -------------------------
async def start_cmd(update: Update, context: ContextTypes.DEFAULT_TYPE):
    chat_id = update.effective_chat.id
    set_mode(chat_id, get_mode(chat_id))  # гарантируем состояние
    mode = get_mode(chat_id)

    if update.message:
        await update.message.reply_text("Клавиатура убрана ✅", reply_markup=ReplyKeyboardRemove())
        await update.message.reply_text(
            "Привет! Выбирай режим кнопками под сообщением 🙂",
            reply_markup=build_inline_kb(mode),
        )



async def help_cmd(update: Update, context: ContextTypes.DEFAULT_TYPE):
    mode = get_mode(update.effective_chat.id)
    if update.message:
        await update.message.reply_text(HELP_TEXT, reply_markup=build_inline_kb(mode))


async def about_cmd(update: Update, context: ContextTypes.DEFAULT_TYPE):
    mode = get_mode(update.effective_chat.id)
    if update.message:
        await update.message.reply_text(ABOUT_TEXT, reply_markup=build_inline_kb(mode))


async def reset_cmd(update: Update, context: ContextTypes.DEFAULT_TYPE):
    chat_id = update.effective_chat.id
    try:
        requests.delete(f"{API_URL}/sessions/{chat_id}", timeout=30)
    except Exception:
        pass
    mode = get_mode(chat_id)
    if update.message:
        await update.message.reply_text("Сессия сброшена ✅", reply_markup=build_inline_kb(mode))


async def short_cmd(update: Update, context: ContextTypes.DEFAULT_TYPE):
    chat_id = update.effective_chat.id
    set_mode(chat_id, MODE_SHORT)
    if update.message:
        await update.message.reply_text(f"Режим: {mode_label(MODE_SHORT)}", reply_markup=build_inline_kb(MODE_SHORT))


async def default_cmd(update: Update, context: ContextTypes.DEFAULT_TYPE):
    chat_id = update.effective_chat.id
    set_mode(chat_id, MODE_DEFAULT)
    if update.message:
        await update.message.reply_text(f"Режим: {mode_label(MODE_DEFAULT)}", reply_markup=build_inline_kb(MODE_DEFAULT))


async def full_cmd(update: Update, context: ContextTypes.DEFAULT_TYPE):
    chat_id = update.effective_chat.id
    set_mode(chat_id, MODE_FULL)
    if update.message:
        await update.message.reply_text(f"Режим: {mode_label(MODE_FULL)}", reply_markup=build_inline_kb(MODE_FULL))


# -------------------------
# Inline callbacks
# -------------------------
async def on_callback(update: Update, context: ContextTypes.DEFAULT_TYPE):
    query = update.callback_query
    if not query or not query.message:
        return
    await query.answer()

    chat_id = query.message.chat_id
    data = (query.data or "").strip()
    current = get_mode(chat_id)

    if data.startswith("mode:"):
        m = data.split(":", 1)[1].strip()
        if m in ("short", "default", "full"):
            new_mode = {"short": MODE_SHORT, "default": MODE_DEFAULT, "full": MODE_FULL}[m]
            set_mode(chat_id, new_mode)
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
# Non-text handler
# -------------------------
async def on_user_non_text(update: Update, context: ContextTypes.DEFAULT_TYPE):
    chat_id = update.effective_chat.id
    mode = get_mode(chat_id)
    kind = detect_media_kind(update)

    if kind == "photo":
        txt = "Я пока работаю только с текстом 🙂\nОпиши, что на картинке и что нужно сделать."
    elif kind == "audio":
        txt = "Пока не умею распознавать голос/аудио.\nНапиши текстом, и я отвечу."
    elif kind == "video":
        txt = "Видео пока не читаю.\nОпиши текстом, что нужно сделать, или пришли ключевые кадры/тезисы."
    elif kind == "document":
        txt = "Файлы пока не анализирую.\nСкопируй сюда текст/фрагмент, который нужно обработать."
    elif kind == "sticker":
        txt = "Стикер зачёт 😄 Но я отвечаю на текст. Напиши вопрос текстом."
    else:
        txt = "Я пока понимаю только текст. Напиши запрос текстом 🙂"

    if update.message:
        await update.message.reply_text(txt, reply_markup=build_inline_kb(mode))
    else:
        await update.effective_chat.send_message(txt, reply_markup=build_inline_kb(mode))


# -------------------------
# Text handler (FIXED)
# -------------------------
async def on_user_text(update: Update, context: ContextTypes.DEFAULT_TYPE):
    # 1) безопасность: message может быть None (у тебя уже ловилось)
    chat_id = update.effective_chat.id
    mode = get_mode(chat_id)

    if not update.message:
        # на всякий случай, если прилетело “текстовое” обновление без message
        await update.effective_chat.send_message("Напиши текстом 🙂", reply_markup=build_inline_kb(mode))
        return

    text = (update.message.text or "").strip()

    # 2) обработка запросов на “генерацию медиа”
    kind = wants_media_generation(text)
    if kind:
        if kind == "image":
            ans = (
                "Я не генерирую картинки прямо в Telegram, но могу сделать промпт.\n"
                "Ответь 3 штуки:\n"
                "1) стиль (фото/киберпанк/аниме/3d)\n"
                "2) что на сцене\n"
                "3) формат (1:1 или 16:9)"
            )
        elif kind == "video":
            ans = (
                "Видео прямо тут не генерирую, но могу собрать промпт/сценарий для Runway/Kling.\n"
                "Скажи: длительность, стиль, что происходит по сценам."
            )
        elif kind == "audio":
            ans = (
                "Музыку прямо тут не генерирую, но могу сделать промпт для Suno/Udio.\n"
                "Скажи жанр, настроение, темп и 2–3 референса по вайбу."
            )
        else:
            ans = (
                "Документ могу подготовить текстом (Markdown/структура), чтобы ты сохранил в Word/PDF.\n"
                "Скажи тему и формат: отчёт/резюме/инструкция/ТЗ."
            )

        await update.message.reply_text(ans, reply_markup=build_inline_kb(mode))
        return

    # 3) основной запрос к API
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

        content = data.get("message", {}).get("content", "")
        out = safe_content_to_text(content).strip() or "Пустой ответ 🤷"

        await send_long(update, out, mode)

    except requests.HTTPError as e:
        await update.message.reply_text(
            f"HTTP error: {e.response.status_code}\n{e.response.text}",
            reply_markup=build_inline_kb(mode),
        )
    except Exception as e:
        await update.message.reply_text(f"Error: {e}", reply_markup=build_inline_kb(mode))
