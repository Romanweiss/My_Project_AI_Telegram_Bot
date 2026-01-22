# main.py
from __future__ import annotations

import json
import os
import re
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Union
from uuid import uuid4

import requests
from fastapi import FastAPI, HTTPException
from fastapi.responses import PlainTextResponse
from pydantic import BaseModel, Field
from starlette.middleware.base import BaseHTTPMiddleware

# Postgres logging (psycopg3)
import psycopg


# =========================
# App + Middleware
# =========================
app = FastAPI()
PG_DSN = os.getenv("PG_DSN")


class JsonUtf8Middleware(BaseHTTPMiddleware):
    async def dispatch(self, request, call_next):
        response = await call_next(request)
        ct = response.headers.get("content-type", "")
        if ct.startswith("application/json") and "charset" not in ct:
            response.headers["content-type"] = "application/json; charset=utf-8"
        return response


app.add_middleware(JsonUtf8Middleware)


# =========================
# Settings
# =========================
OLLAMA_CHAT_URL = os.getenv("OLLAMA_CHAT_URL", "http://localhost:11434/api/chat")
OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434/api/generate")
DEFAULT_MODEL = os.getenv("OLLAMA_MODEL", "gemma3:latest")
OLLAMA_TIMEOUT = int(os.getenv("OLLAMA_TIMEOUT", "120"))

PG_DSN = os.getenv("PG_DSN")  # postgresql://user:pass@host:5432/db

BASE_DIR = Path(__file__).resolve().parent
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


# =========================
# Schemas
# =========================
class GenerateRequest(BaseModel):
    prompt: str
    model: Optional[str] = None

    temperature: Optional[float] = None
    top_p: Optional[float] = None
    seed: Optional[int] = None
    num_predict: Optional[int] = None
    top_k: Optional[int] = None
    repeat_penalty: Optional[float] = None
    # stop лучше пока не использовать (может резать списки)
    # stop: Optional[List[str]] = None


class GenerateResponse(BaseModel):
    id: str
    created_at: datetime
    model: str
    response: str
    source: str


class ChatMessage(BaseModel):
    role: Literal["system", "user", "assistant"]
    content: Union[str, Dict[str, Any]]


class ChatRequest(BaseModel):
    messages: List[ChatMessage]
    model: Optional[str] = None
    session_id: Optional[str] = None

    response_mode: Literal["default", "one_word", "short", "json"] = "default"

    # sampling / limits
    temperature: Optional[float] = None
    top_p: Optional[float] = None
    seed: Optional[int] = None
    num_predict: Optional[int] = None
    top_k: Optional[int] = None
    repeat_penalty: Optional[float] = None
    # stop: Optional[List[str]] = None

    # JSON mode
    json_schema: Optional[dict] = None
    strict_json: bool = False

    # Telegram metadata (optional; telegram_bot.py может присылать)
    chat_id: Optional[int] = None
    user_id: Optional[int] = None
    username: Optional[str] = None


class ChatResponse(BaseModel):
    id: str
    created_at: datetime
    model: str
    message: ChatMessage
    source: str
    session_id: str


class SystemPromptUpdate(BaseModel):
    system_prompt: str = Field(..., min_length=1)


# =========================
# In-memory sessions
# =========================
SESSIONS: Dict[str, List[ChatMessage]] = {}
MAX_HISTORY_MESSAGES = 50


# =========================
# Helpers
# =========================
def pg_enabled() -> bool:
    return bool(PG_DSN)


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
):
    """
    Синхронная запись лога. Если БД недоступна — не валим API.
    """
    if not pg_enabled():
        return

    try:
        with psycopg.connect(PG_DSN, autocommit=True) as conn:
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
    except Exception:
        # deliberately swallow errors to keep API stable
        return


def build_ollama_options(req: BaseModel) -> dict:
    opts: dict = {}
    for key in ("temperature", "top_p", "top_k", "repeat_penalty", "seed", "num_predict"):
        if hasattr(req, key):
            val = getattr(req, key, None)
            if val is not None:
                opts[key] = val
    return opts


def default_num_predict_for_mode(mode: str) -> int:
    if mode == "one_word":
        return 24
    if mode == "short":
        return 256
    if mode == "json":
        return 256
    return 768  # чуть больше, чтобы списки не резались


def system_instruction_for_mode(mode: str, schema: Optional[dict]) -> str:
    base = load_system_prompt().strip()

    if mode == "one_word":
        return base + "\n\nОтвечай строго одним словом. Без пояснений."

    if mode == "short":
        # ВАЖНО: short не должен резать списки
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

    return base


def ensure_system_message(messages: List[ChatMessage], mode: str, schema: Optional[dict]) -> List[ChatMessage]:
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
    # soft-short: до 2 предложений, но если модель сама дала список — лучше не резать.
    t = (text or "").strip()
    if "\n" in t and re.search(r"(^|\n)\s*(\d+[\).\]]|-|\*)\s+", t):
        return t  # похоже на список — не режем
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
    return content


def extract_prompt_text(req_messages: List[ChatMessage]) -> str:
    """
    Для логов: вытаскиваем весь пользовательский текст из входящего запроса.
    """
    parts = []
    for m in req_messages:
        if m.role == "user":
            if isinstance(m.content, dict):
                parts.append(json.dumps(m.content, ensure_ascii=False))
            else:
                parts.append(str(m.content))
    return "\n\n".join(parts).strip()


# =========================
# Routes
# =========================
@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/system", response_class=PlainTextResponse)
def get_system():
    return load_system_prompt()


@app.post("/system", response_class=PlainTextResponse)
def set_system(req: SystemPromptUpdate):
    text = req.system_prompt.strip()
    SYSTEM_PROMPT_PATH.parent.mkdir(parents=True, exist_ok=True)
    SYSTEM_PROMPT_PATH.write_text(text + "\n", encoding="utf-8")
    return load_system_prompt()


@app.post("/generate", response_model=GenerateResponse)
def generate(req: GenerateRequest):
    model_to_use = req.model or DEFAULT_MODEL

    payload = {"model": model_to_use, "prompt": req.prompt, "stream": False}

    opts = build_ollama_options(req)
    if "num_predict" not in opts:
        opts["num_predict"] = 512
    payload["options"] = opts

    t0 = time.perf_counter()
    ok = True
    err_text: Optional[str] = None
    response_text = ""

    try:
        r = requests.post(OLLAMA_URL, json=payload, timeout=OLLAMA_TIMEOUT)
        r.raise_for_status()
        data = r.json()
        response_text = data.get("response", "")
        model_from = data.get("model", model_to_use)
    except Exception as e:
        ok = False
        err_text = str(e)
        model_from = model_to_use
        raise
    finally:
        latency_ms = int((time.perf_counter() - t0) * 1000)
        # логируем как "generate" запрос (session_id None)
        pg_log_llm_request(
            session_id="generate",
            chat_id=None,
            user_id=None,
            username=None,
            mode="generate",
            model=model_from,
            options=opts,
            prompt=req.prompt,
            response=response_text,
            latency_ms=latency_ms,
            ok=ok,
            error=err_text,
        )

    return GenerateResponse(
        id=str(uuid4()),
        created_at=datetime.now(timezone.utc),
        model=model_from,
        response=response_text,
        source="ollama",
    )


@app.post("/chat", response_model=ChatResponse)
def chat(req: ChatRequest):
    if req.response_mode == "json" and req.strict_json and not req.json_schema:
        raise HTTPException(status_code=400, detail="strict_json=true requires json_schema")

    model_to_use = req.model or DEFAULT_MODEL
    session_id = req.session_id or str(uuid4())

    # history
    history = SESSIONS.get(session_id, [])
    history = ensure_system_message(history, req.response_mode, req.json_schema)
    history.extend(req.messages)

    # trim
    if len(history) > MAX_HISTORY_MESSAGES:
        history = [history[0]] + history[-(MAX_HISTORY_MESSAGES - 1) :]

    # Ollama expects string content
    ollama_messages = []
    for m in history:
        if isinstance(m.content, dict):
            content_str = json.dumps(m.content, ensure_ascii=False)
        else:
            content_str = str(m.content)
        ollama_messages.append({"role": m.role, "content": content_str})

    payload = {"model": model_to_use, "messages": ollama_messages, "stream": False}

    opts = build_ollama_options(req)

    if "num_predict" not in opts:
        opts["num_predict"] = default_num_predict_for_mode(req.response_mode)
    if "temperature" not in opts:
        opts["temperature"] = 0.9 if req.response_mode != "one_word" else 0.2
    if "top_p" not in opts:
        opts["top_p"] = 0.95

    payload["options"] = opts

    t0 = time.perf_counter()
    ok = True
    err_text: Optional[str] = None
    model_from = model_to_use
    final_content_for_log = ""

    prompt_for_log = extract_prompt_text(req.messages)

    try:
        r = requests.post(OLLAMA_CHAT_URL, json=payload, timeout=OLLAMA_TIMEOUT)
        r.raise_for_status()
        data = r.json()

        msg = data.get("message") or {}
        raw_text = msg.get("content", "")
        model_from = data.get("model", model_to_use)

        final_content = apply_response_mode(req.response_mode, raw_text, req.json_schema)

        # strict json schema
        if req.response_mode == "json" and req.strict_json and req.json_schema:
            ok_schema, err_schema = validate_simple_json_schema(final_content, req.json_schema)
            if not ok_schema:
                raise HTTPException(status_code=422, detail=f"JSON schema validation failed: {err_schema}")

        # для лога приводим к строке
        if isinstance(final_content, dict):
            final_content_for_log = json.dumps(final_content, ensure_ascii=False)
        else:
            final_content_for_log = str(final_content)

        assistant_msg = ChatMessage(role=msg.get("role", "assistant"), content=final_content)

    except Exception as e:
        ok = False
        err_text = str(e)
        raise
    finally:
        latency_ms = int((time.perf_counter() - t0) * 1000)
        pg_log_llm_request(
            session_id=session_id,
            chat_id=req.chat_id,
            user_id=req.user_id,
            username=req.username,
            mode=req.response_mode,
            model=model_from,
            options=opts,
            prompt=prompt_for_log,
            response=final_content_for_log,
            latency_ms=latency_ms,
            ok=ok,
            error=err_text,
        )

    history.append(assistant_msg)
    SESSIONS[session_id] = history

    return ChatResponse(
        id=str(uuid4()),
        created_at=datetime.now(timezone.utc),
        model=model_from,
        message=assistant_msg,
        source="ollama",
        session_id=session_id,
    )


@app.get("/sessions/{session_id}", response_model=List[ChatMessage])
def get_session(session_id: str):
    return SESSIONS.get(session_id, [])


@app.delete("/sessions/{session_id}")
def delete_session(session_id: str):
    existed = session_id in SESSIONS
    SESSIONS.pop(session_id, None)
    return {"deleted": existed, "session_id": session_id}
