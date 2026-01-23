from __future__ import annotations

import json
from typing import Optional

import psycopg

from .settings import get_pg_dsn

def pg_enabled() -> bool:
    return bool(get_pg_dsn())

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
) -> None:
    """
    Синхронная запись лога. Если БД недоступна — не валим API.
    """
    dsn = get_pg_dsn()
    if not dsn:
        return

    try:
        with psycopg.connect(dsn, autocommit=True) as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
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
                    """,
                    {
                        "session_id": session_id,
                        "chat_id": chat_id,
                        "user_id": user_id,
                        "username": username,
                        "mode": mode,
                        "model": model,
                        "options": json.dumps(options, ensure_ascii=False),
                        "prompt": prompt,
                        "response": response,
                        "prompt_len": len(prompt or ""),
                        "response_len": len(response or ""),
                        "latency_ms": latency_ms,
                        "ok": ok,
                        "error": error,
                    },
                )
    except Exception as e:
        # оставляем безопасный print как раньше
        import traceback
        print("pg_log_llm_request FAILED:", e)
        traceback.print_exc()
