# llm_api/core/pg_logger.py
from __future__ import annotations

import json
import os
from typing import Optional, Any

import psycopg
from psycopg import errors as pg_errors

from .settings import get_pg_dsn
from .intent import detect_intent


def pg_enabled() -> bool:
    return bool(get_pg_dsn())


def _first_accept_language(value: Optional[str]) -> Optional[str]:
    """
    "ru-RU,ru;q=0.9,en;q=0.8" -> "ru-RU"
    """
    if not value:
        return None
    v = value.split(",")[0].strip()
    return v or None


def _truncate(s: Optional[str], limit: int) -> Optional[str]:
    if s is None:
        return None
    if limit <= 0:
        return s
    return s if len(s) <= limit else (s[:limit] + "…")


def pg_log_llm_request(
    *,
    session_id: str,
    chat_id: Optional[int],
    user_id: Optional[int],
    username: Optional[str],
    mode: str,
    model: str,
    options: dict,
    prompt: str,
    response: str,
    latency_ms: int,
    ok: bool,
    error: Optional[str],

    # ✅ новые поля (все optional)
    ip_inet: Optional[str] = None,
    user_agent: Optional[str] = None,
    lang: Optional[str] = None,
    intent: Optional[str] = None,
) -> None:
    """
    Синхронная запись лога.
    ВАЖНО: если БД недоступна или схема не совпала — API не падает.
    """

    dsn = get_pg_dsn()
    if not dsn:
        return

    # мягкие лимиты, чтобы база не пухла бесконтрольно
    prompt_limit = int(os.getenv("PG_LOG_PROMPT_LIMIT", "8000"))
    resp_limit = int(os.getenv("PG_LOG_RESPONSE_LIMIT", "12000"))
    ua_limit = int(os.getenv("PG_LOG_UA_LIMIT", "512"))
    err_limit = int(os.getenv("PG_LOG_ERROR_LIMIT", "1500"))

    prompt_s = _truncate(prompt or "", prompt_limit) or ""
    resp_s = _truncate(response or "", resp_limit) or ""
    ua_s = _truncate(user_agent, ua_limit)
    err_s = _truncate(error, err_limit)

    lang_norm = _first_accept_language(lang)
    intent_norm = intent or detect_intent(prompt_s)

    payload: dict[str, Any] = {
        "session_id": session_id,
        "chat_id": chat_id,
        "user_id": user_id,
        "username": username,
        "mode": mode,
        "model": model,
        "options": json.dumps(options or {}, ensure_ascii=False),
        "prompt": prompt_s,
        "response": resp_s,
        "prompt_len": len(prompt or ""),
        "response_len": len(response or ""),
        "latency_ms": latency_ms,
        "ok": ok,
        "error": err_s,

        # новые поля
        "ip_inet": ip_inet,
        "user_agent": ua_s,
        "lang": lang_norm,
        "intent": intent_norm,
    }
    print("LOGGER DEBUG:", ip_inet, user_agent, lang, intent_norm)
    # 1) пробуем расширенную схему
    sql_new = """
        INSERT INTO llm_requests(
          session_id, chat_id, user_id, username,
          mode, model, options,
          prompt, response,
          prompt_len, response_len,
          latency_ms, ok, error,
          ip_inet, user_agent, lang, intent
        )
        VALUES (
          %(session_id)s, %(chat_id)s, %(user_id)s, %(username)s,
          %(mode)s, %(model)s, %(options)s,
          %(prompt)s, %(response)s,
          %(prompt_len)s, %(response_len)s,
          %(latency_ms)s, %(ok)s, %(error)s,
          %(ip_inet)s, %(user_agent)s, %(lang)s, %(intent)s
        )
    """
    print("LOGGER DEBUG:", ip_inet, user_agent, lang, intent_norm)
    # 2) фоллбек на старую схему (если колонок нет)
    sql_old = """
        INSERT INTO llm_requests(
          session_id, chat_id, user_id, username,
          mode, model, options,
          prompt, response,
          prompt_len, response_len,
          latency_ms, ok, error
        )
        VALUES (
          %(session_id)s, %(chat_id)s, %(user_id)s, %(username)s,
          %(mode)s, %(model)s, %(options)s,
          %(prompt)s, %(response)s,
          %(prompt_len)s, %(response_len)s,
          %(latency_ms)s, %(ok)s, %(error)s
        )
    """

    try:
        with psycopg.connect(dsn, autocommit=True) as conn:
            with conn.cursor() as cur:
                try:
                    cur.execute(sql_new, payload)
                except (pg_errors.UndefinedColumn, pg_errors.UndefinedTable, pg_errors.SyntaxError):
                    # схема ещё не мигрировала — не ломаемся, пишем по-старому
                    cur.execute(sql_old, payload)
    except Exception:
        # намеренно молчим: логгер не должен валить API
        return
