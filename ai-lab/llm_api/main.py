from __future__ import annotations

import json
import os
import time
import re
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union
from uuid import uuid4

import psycopg
import requests
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import PlainTextResponse
from pydantic import BaseModel, Field


# =========================
# Settings
# =========================
OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434/api/generate")
OLLAMA_CHAT_URL = os.getenv("OLLAMA_CHAT_URL", "http://localhost:11434/api/chat")
OLLAMA_TIMEOUT = float(os.getenv("OLLAMA_TIMEOUT", "120"))

DEFAULT_MODEL = os.getenv("DEFAULT_MODEL", "gemma3:latest")

PG_DSN = os.getenv("PG_DSN", "").strip()  # e.g. postgresql://user:pass@host:5432/db
MAX_HISTORY_MESSAGES = int(os.getenv("MAX_HISTORY_MESSAGES", "20"))

SYSTEM_PROMPT_PATH = Path(os.getenv("SYSTEM_PROMPT_PATH", "system_prompt.txt"))


# =========================
# Models
# =========================
class ChatMessage(BaseModel):
    role: str
    content: Union[str, Dict[str, Any]]


class ChatRequest(BaseModel):
    messages: List[ChatMessage]
    model: Optional[str] = None
    session_id: Optional[str] = None

    # telegram metadata (optional)
    chat_id: Optional[int] = None
    user_id: Optional[int] = None
    username: Optional[str] = None

    # response mode
    response_mode: str = Field(default="default")  # short/default/full/json/one_word
    strict_json: bool = False
    json_schema: Optional[Dict[str, Any]] = None

    # generation options
    temperature: Optional[float] = None
    top_p: Optional[float] = None
    num_predict: Optional[int] = None


class ChatResponse(BaseModel):
    id: str
    created_at: datetime
    model: str
    message: ChatMessage
    source: str
    session_id: str


class GenerateRequest(BaseModel):
    prompt: str
    model: Optional[str] = None
    temperature: Optional[float] = None
    top_p: Optional[float] = None
    num_predict: Optional[int] = None


class GenerateResponse(BaseModel):
    id: str
    created_at: datetime
    model: str
    response: str
    source: str


class SystemPromptUpdate(BaseModel):
    system_prompt: str


# =========================
# App state
# =========================
app = FastAPI()
SESSIONS: Dict[str, List[ChatMessage]] = {}


# =========================
# Helpers: system prompt
# =========================
def load_system_prompt() -> str:
    if SYSTEM_PROMPT_PATH.exists():
        return SYSTEM_PROMPT_PATH.read_text(encoding="utf-8").strip()
    return "You are a helpful assistant."


def ensure_system_message(history: List[ChatMessage], response_mode: str, json_schema: Optional[dict]) -> List[ChatMessage]:
    sys = load_system_prompt()
    # for JSON mode we can optionally enforce constraints, but keep it simple here
    if history and history[0].role == "system":
        history[0] = ChatMessage(role="system", content=sys)
        return history
    return [ChatMessage(role="system", content=sys)] + history


# =========================
# Helpers: intent + headers
# =========================
def detect_intent(text: str) -> str:
    t = (text or "").lower().strip()

    if re.search(r"\b(переведи|translate|translation)\b", t):
        return "translation"
    if re.search(r"\b(рецепт|как приготовить|ингредиент)\b", t):
        return "recipe"
    if re.search(r"\b(sql|python|django|docker|ошибка|traceback|stack)\b", t):
        return "dev_help"
    if re.search(r"\b(что такое|объясни|расскажи|почему)\b", t):
        return "qa"
    return "other"


def parse_accept_language(value: Optional[str]) -> Optional[str]:
    if not value:
        return None
    # "ru-RU,ru;q=0.9,en-US;q=0.8" -> "ru"
    first = value.split(",")[0].strip()
    if not first:
        return None
    return first.split("-")[0].lower()[:8]


def get_client_ip(request: Request) -> Optional[str]:
    # If you ever add reverse proxy: prefer X-Forwarded-For
    xff = request.headers.get("x-forwarded-for")
    if xff:
        # "client, proxy1, proxy2" -> "client"
        return xff.split(",")[0].strip()
    if request.client:
        return request.client.host
    return None


# =========================
# Helpers: schema validation (simple)
# =========================
def validate_simple_json_schema(text: str, schema: Dict[str, Any]) -> Tuple[bool, str]:
    try:
        obj = json.loads(text)
    except Exception as e:
        return False, f"Invalid JSON: {e}"

    if schema.get("type") == "object" and "properties" in schema:
        props = schema["properties"]
        required = schema.get("required", [])
        for k in required:
            if k not in obj:
                return False, f"Missing required key: {k}"
        for k, spec in props.items():
            if k in obj and "type" in spec:
                t = spec["type"]
                if t == "string" and not isinstance(obj[k], str):
                    return False, f"Key '{k}' must be string"
                if t == "number" and not isinstance(obj[k], (int, float)):
                    return False, f"Key '{k}' must be number"
                if t == "integer" and not isinstance(obj[k], int):
                    return False, f"Key '{k}' must be integer"
                if t == "boolean" and not isinstance(obj[k], bool):
                    return False, f"Key '{k}' must be boolean"
                if t == "array" and not isinstance(obj[k], list):
                    return False, f"Key '{k}' must be array"
                if t == "object" and not isinstance(obj[k], dict):
                    return False, f"Key '{k}' must be object"
    return True, ""


# =========================
# Helpers: response mode
# =========================
def default_num_predict_for_mode(response_mode: str) -> int:
    if response_mode == "short":
        return 160
    if response_mode == "full":
        return 1400
    if response_mode == "one_word":
        return 5
    if response_mode == "json":
        return 768
    return 650


def apply_response_mode(response_mode: str, raw_text: str, json_schema: Optional[dict]) -> Union[str, Dict[str, Any]]:
    t = (raw_text or "").strip()

    if response_mode == "one_word":
        # keep only first token-ish
        return t.split()[0] if t else ""

    if response_mode == "json":
        # attempt parse; if fails return raw string
        try:
            return json.loads(t)
        except Exception:
            return t

    # default/short/full: just return text, you control lengths via num_predict
    return t


def build_ollama_options(req: Union[ChatRequest, GenerateRequest]) -> Dict[str, Any]:
    opts: Dict[str, Any] = {}
    if getattr(req, "temperature", None) is not None:
        opts["temperature"] = req.temperature
    if getattr(req, "top_p", None) is not None:
        opts["top_p"] = req.top_p
    if getattr(req, "num_predict", None) is not None:
        opts["num_predict"] = req.num_predict
    return opts


def extract_prompt_text(messages: List[ChatMessage]) -> str:
    parts = []
    for m in messages:
        if m.role == "user":
            if isinstance(m.content, dict):
                parts.append(json.dumps(m.content, ensure_ascii=False))
            else:
                parts.append(str(m.content))
    return "\n\n".join(parts).strip()


# =========================
# Postgres logger
# =========================
def pg_log_llm_request(
    *,
    session_id: str,
    chat_id: Optional[int],
    user_id: Optional[int],
    username: Optional[str],
    mode: str,
    model: str,
    options: Dict[str, Any],
    prompt: str,
    response: str,
    latency_ms: int,
    ok: bool,
    error: Optional[str],
    ip: Optional[str] = None,
    user_agent: Optional[str] = None,
    lang: Optional[str] = None,
    intent: Optional[str] = None,
) -> None:
    if not PG_DSN:
        return

    options_json = json.dumps(options or {}, ensure_ascii=False)

    prompt_len = len(prompt or "")
    response_len = len(response or "")

    base_cols = """
        ts, session_id, chat_id, user_id, username, mode, model, options,
        prompt, response, prompt_len, response_len, latency_ms, ok, error,
        user_agent, lang, intent
    """

    base_vals = """
        now(), %s, %s, %s, %s, %s, %s, %s,
        %s, %s, %s, %s, %s, %s, %s,
        %s, %s, %s
    """

    params_common = [
        session_id,
        chat_id,
        user_id,
        username,
        mode,
        model,
        options_json,
        prompt,
        response,
        prompt_len,
        response_len,
        latency_ms,
        ok,
        error,
        user_agent,
        lang,
        intent,
    ]

    # We handle both possible column names: ip OR ip_inet
    sql_try_ip = f"""
        INSERT INTO llm_requests (
            {base_cols}, ip
        )
        VALUES (
            {base_vals}, %s
        )
    """

    sql_try_ip_inet = f"""
        INSERT INTO llm_requests (
            {base_cols}, ip_inet
        )
        VALUES (
            {base_vals}, %s
        )
    """

    try:
        with psycopg.connect(PG_DSN) as conn:
            with conn.cursor() as cur:
                try:
                    cur.execute(sql_try_ip, params_common + [ip])
                except Exception:
                    # fallback to ip_inet if column name differs
                    cur.execute(sql_try_ip_inet, params_common + [ip])
            conn.commit()
    except Exception as e:
        # don't break API on logging issues
        print("pg_log_llm_request failed:", e)


# =========================
# Routes
# =========================
@app.get("/health")
def health():
    return {"status": "ok", "pg_enabled": bool(PG_DSN)}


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
def generate(req: GenerateRequest, request: Request):
    model_to_use = req.model or DEFAULT_MODEL

    payload = {"model": model_to_use, "prompt": req.prompt, "stream": False}

    opts = build_ollama_options(req)
    if "num_predict" not in opts:
        opts["num_predict"] = 512
    payload["options"] = opts

    # headers/meta
    ip = get_client_ip(request)
    user_agent = request.headers.get("user-agent")
    lang = parse_accept_language(request.headers.get("accept-language"))
    intent = detect_intent(req.prompt)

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
            ip=ip,
            user_agent=user_agent,
            lang=lang,
            intent=intent,
        )

    return GenerateResponse(
        id=str(uuid4()),
        created_at=datetime.now(timezone.utc),
        model=model_from,
        response=response_text,
        source="ollama",
    )


@app.post("/chat", response_model=ChatResponse)
def chat(req: ChatRequest, request: Request):
    if req.response_mode == "json" and req.strict_json and not req.json_schema:
        raise HTTPException(status_code=400, detail="strict_json=true requires json_schema")

    model_to_use = req.model or DEFAULT_MODEL
    session_id = req.session_id or str(uuid4())

    # headers/meta
    ip = get_client_ip(request)
    user_agent = request.headers.get("user-agent")
    lang = parse_accept_language(request.headers.get("accept-language"))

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
    intent = detect_intent(prompt_for_log)

    try:
        r = requests.post(OLLAMA_CHAT_URL, json=payload, timeout=OLLAMA_TIMEOUT)
        r.raise_for_status()
        data = r.json()

        msg = data.get("message") or {}
        raw_text = msg.get("content", "")
        model_from = data.get("model", model_to_use)

        final_content = apply_response_mode(req.response_mode, raw_text, req.json_schema)

        if req.response_mode == "json" and req.strict_json and req.json_schema:
            ok_schema, err_schema = validate_simple_json_schema(
                json.dumps(final_content, ensure_ascii=False) if isinstance(final_content, dict) else str(final_content),
                req.json_schema,
            )
            if not ok_schema:
                raise HTTPException(status_code=422, detail=f"JSON schema validation failed: {err_schema}")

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
            ip=ip,
            user_agent=user_agent,
            lang=lang,
            intent=intent,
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
