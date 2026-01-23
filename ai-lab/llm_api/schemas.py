# schemas.py
from __future__ import annotations

from datetime import datetime
from typing import Any, Dict, List, Literal, Optional, Union

from pydantic import BaseModel, Field


# ========
# Types
# ========
ResponseMode = Literal["default", "short", "full", "one_word", "json"]


# ========
# Schemas
# ========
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

    # ✅ КЛЮЧЕВОЕ: response_mode должен быть реальным полем, а не вложенным типом
    response_mode: ResponseMode = "default"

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
