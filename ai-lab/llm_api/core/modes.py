from __future__ import annotations

import json
import re
from typing import Any, Optional

from ..schemas import ChatMessage
from .settings import load_system_prompt

def default_num_predict_for_mode(mode: str) -> int:
    if mode == "one_word":
        return 24
    if mode == "short":
        return 256
    if mode == "json":
        return 256
    if mode == "full":
        return 1536
    return 768

def system_instruction_for_mode(mode: str, schema: Optional[dict]) -> str:
    base = load_system_prompt().strip()

    if mode == "one_word":
        return base + "\n\nОтвечай строго одним словом. Без пояснений."

    if mode == "short":
        return (
            base
            + "\n\nРежим SHORT: отвечай кратко (обычно 1–3 предложения). "
            "Но если просят список/шаги/таблицу/несколько пунктов — дай полный список без сокращений."
        )

    if mode == "json":
        schema_txt = ""
        if schema:
            schema_txt = "\n\nСхема (JSON Schema subset):\n" + json.dumps(schema, ensure_ascii=False)
        return (
            base
            + "\n\nВерни ответ СТРОГО как валидный JSON-объект.\n"
            "Только JSON, без текста вокруг.\n"
            "Не используй markdown.\n"
            'Если сомневаешься — используй {"answer":"..."}.\n'
            + schema_txt
        )

    if mode == "full":
        return (
            base
            + "\n\nРежим FULL: отвечай максимально подробно и структурировано. "
            "Если уместно — добавляй шаги, примеры, альтернативы и подводные камни."
        )

    return base

def ensure_system_message(messages: list[ChatMessage], mode: str, schema: Optional[dict]) -> list[ChatMessage]:
    system_text = system_instruction_for_mode(mode, schema)

    if messages and messages[0].role == "system":
        messages[0] = ChatMessage(role="system", content=system_text)
        return messages

    return [ChatMessage(role="system", content=system_text)] + messages

def enforce_one_word(text: str) -> str:
    t = (text or "").strip()
    m = re.search(r"[A-Za-zА-Яа-яЁё0-9_-]+", t)
    return m.group(0) if m else (t[:1] if t else "")

def enforce_short(text: str) -> str:
    t = (text or "").strip()
    if "\n" in t and re.search(r"(^|\n)\s*(\d+[\).\]]|-|\*)\s+", t):
        return t
    parts = re.split(r"(?<=[.!?…])\s+", t)
    parts = [p for p in parts if p.strip()]
    if not parts:
        return t
    return " ".join(parts[:2]).strip()

def _type_ok(value, t: str) -> bool:
    if t == "string":
        return isinstance(value, str)
    if t == "number":
        return isinstance(value, (int, float)) and not isinstance(value, bool)
    if t == "integer":
        return isinstance(value, int) and not isinstance(value, bool)
    if t == "boolean":
        return isinstance(value, bool)
    if t == "object":
        return isinstance(value, dict)
    if t == "array":
        return isinstance(value, list)
    return True

def validate_simple_json_schema(obj: dict, schema: dict) -> tuple[bool, str]:
    if not isinstance(schema, dict):
        return True, ""

    if schema.get("type") and not _type_ok(obj, schema["type"]):
        return False, f"schema.type ожидается {schema['type']}"

    if schema.get("type") == "object":
        if not isinstance(obj, dict):
            return False, "ожидался object"

        required = schema.get("required", [])
        for k in required:
            if k not in obj:
                return False, f"нет обязательного поля '{k}'"

        props = schema.get("properties", {})
        for k, rule in props.items():
            if k not in obj:
                continue
            if isinstance(rule, dict) and rule.get("type"):
                if rule["type"] == "array":
                    if not isinstance(obj[k], list):
                        return False, f"поле '{k}' должно быть array"
                    items = rule.get("items", {})
                    itype = items.get("type")
                    if itype:
                        for i, v in enumerate(obj[k]):
                            if not _type_ok(v, itype):
                                return False, f"элемент '{k}[{i}]' должен быть {itype}"
                else:
                    if not _type_ok(obj[k], rule["type"]):
                        return False, f"поле '{k}' должно быть {rule['type']}"

    return True, ""

def enforce_json(text: str, schema: Optional[dict]) -> dict:
    t = (text or "").strip()
    obj: Optional[dict] = None

    try:
        parsed = json.loads(t)
        if isinstance(parsed, dict):
            obj = parsed
    except Exception:
        obj = None

    if obj is None and "{" in t and "}" in t:
        start = t.find("{")
        end = t.rfind("}")
        candidate = t[start : end + 1]
        try:
            parsed = json.loads(candidate)
            if isinstance(parsed, dict):
                obj = parsed
        except Exception:
            obj = None

    if obj is None:
        obj = {"answer": t}

    if schema:
        ok, _ = validate_simple_json_schema(obj, schema)
        if ok:
            return obj
        req = schema.get("required", [])
        if "answer" in req and "answer" not in obj:
            obj["answer"] = t
        return obj

    return obj

def apply_response_mode(mode: str, content: str, schema: Optional[dict]) -> Any:
    if mode == "one_word":
        return enforce_one_word(content)
    if mode == "short":
        return enforce_short(content)
    if mode == "json":
        return enforce_json(content, schema)
    # full/default: без пост-обработки
    return content

def extract_prompt_text(req_messages: list[ChatMessage]) -> str:
    parts: list[str] = []
    for m in req_messages:
        if m.role == "user":
            if isinstance(m.content, dict):
                parts.append(json.dumps(m.content, ensure_ascii=False))
            else:
                parts.append(str(m.content))
    return "\n\n".join(parts).strip()
