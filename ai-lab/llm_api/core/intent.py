# llm_api/core/intent.py
from __future__ import annotations

import re

_INTENTS: list[tuple[str, str]] = [
    ("translation", r"\b(переведи|перевод|translate|translation)\b"),
    ("recipe", r"\b(рецепт|как приготовить|ингредиент|готовить)\b"),
    ("dev_help", r"\b(sql|python|django|docker|ошибка|traceback|stack|exception|psycopg|postgres)\b"),
    ("qa", r"\b(что такое|объясни|расскажи|почему|зачем|как работает)\b"),
]

def detect_intent(text: str) -> str:
    t = (text or "").lower().strip()
    if not t:
        return "other"
    for name, pat in _INTENTS:
        if re.search(pat, t):
            return name
    return "other"
