from __future__ import annotations

import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[1]  # .../llm_api
SYSTEM_PROMPT_PATH = BASE_DIR / "system_prompt.txt"

DEFAULT_SYSTEM_PROMPT = (
    "Ты — помощник.\n"
    "Правила:\n"
    "1) Отвечай по делу и полностью выполняй запрос пользователя.\n"
    "2) Если пользователь просит список/таблицу/несколько пунктов — выдай все пункты, не сокращай.\n"
    "3) Если запрос неполный — задай 1 уточняющий вопрос.\n"
    "4) Не выдумывай факты.\n"
    "5) Если не уверен — прямо скажи, что не уверен.\n"
)

def load_system_prompt() -> str:
    try:
        return SYSTEM_PROMPT_PATH.read_text(encoding="utf-8")
    except FileNotFoundError:
        return DEFAULT_SYSTEM_PROMPT

def get_pg_dsn() -> str | None:
    return os.getenv("PG_DSN")

def get_ollama_chat_url() -> str:
    return os.getenv("OLLAMA_CHAT_URL", "http://localhost:11434/api/chat")

def get_ollama_generate_url() -> str:
    return os.getenv("OLLAMA_URL", "http://localhost:11434/api/generate")

def get_default_model() -> str:
    return os.getenv("OLLAMA_MODEL", "gemma3:latest")

def get_ollama_timeout() -> int:
    return int(os.getenv("OLLAMA_TIMEOUT", "120"))
