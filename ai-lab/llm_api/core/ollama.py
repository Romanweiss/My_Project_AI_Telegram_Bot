from __future__ import annotations

from typing import Any, Optional

import requests

from .settings import get_ollama_chat_url, get_ollama_generate_url, get_ollama_timeout

def build_ollama_options(req: Any) -> dict:
    opts: dict = {}
    for key in ("temperature", "top_p", "top_k", "repeat_penalty", "seed", "num_predict"):
        if hasattr(req, key):
            val = getattr(req, key, None)
            if val is not None:
                opts[key] = val
    return opts

def call_generate(*, model: str, prompt: str, options: dict) -> tuple[str, str]:
    payload = {"model": model, "prompt": prompt, "stream": False, "options": options}
    r = requests.post(get_ollama_generate_url(), json=payload, timeout=get_ollama_timeout())
    r.raise_for_status()
    data = r.json()
    return data.get("model", model), data.get("response", "")

def call_chat(*, model: str, messages: list[dict], options: dict) -> tuple[str, dict]:
    payload = {"model": model, "messages": messages, "stream": False, "options": options}
    r = requests.post(get_ollama_chat_url(), json=payload, timeout=get_ollama_timeout())
    r.raise_for_status()
    data = r.json()
    return data.get("model", model), (data.get("message") or {})
