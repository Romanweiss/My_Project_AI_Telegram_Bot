import asyncio
import json
import re
from typing import Optional

from telegram import Update
from telegram.constants import ChatAction

from .config import TELEGRAM_SAFE_LIMIT
from .ui import build_inline_kb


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
        if update.message:
            await update.message.reply_text("Пустой ответ 🤷", reply_markup=build_inline_kb(mode))
        return

    try:
        await update.effective_chat.send_action(ChatAction.TYPING)
    except Exception:
        pass

    for i, part in enumerate(parts):
        try:
            reply_kb = build_inline_kb(mode) if i == len(parts) - 1 else None
            if update.message:
                await update.message.reply_text(part, reply_markup=reply_kb)
            else:
                await update.effective_chat.send_message(part, reply_markup=reply_kb)
            await asyncio.sleep(0.15)
        except Exception:
            tiny = part
            step = 1200
            for j in range(0, len(tiny), step):
                reply_kb = build_inline_kb(mode) if (i == len(parts) - 1 and j + step >= len(tiny)) else None
                if update.message:
                    await update.message.reply_text(tiny[j : j + step], reply_markup=reply_kb)
                else:
                    await update.effective_chat.send_message(tiny[j : j + step], reply_markup=reply_kb)
                await asyncio.sleep(0.2)


def detect_media_kind(update: Update) -> Optional[str]:
    m = update.message
    if not m:
        return None
    if m.photo:
        return "photo"
    if m.voice or m.audio:
        return "audio"
    if m.video or m.video_note:
        return "video"
    if m.document:
        return "document"
    if m.sticker:
        return "sticker"
    return None


def wants_media_generation(text: str) -> Optional[str]:
    t = (text or "").lower()
    if any(k in t for k in ["сгенерируй карт", "сделай картин", "нарисуй", "изображени", "арт ", "art "]):
        return "image"
    if any(k in t for k in ["сгенерируй видео", "сделай видео", "видео-ролик", "ролик"]):
        return "video"
    if any(k in t for k in ["сгенерируй музыку", "сгенерируй звук", "сделай трек", "бит", "suno", "udio"]):
        return "audio"
    if any(k in t for k in ["сделай документ", "pdf", "docx", "word", "презентац", "pptx"]):
        return "document"
    return None


def safe_content_to_text(content) -> str:
    # если API вернул dict (json mode), пытаемся достать answer
    if isinstance(content, dict):
        return str(content.get("answer", content))
    return str(content)
