from __future__ import annotations
from dataclasses import dataclass

from .config import MODE_DEFAULT, MODE_SHORT, MODE_FULL


@dataclass
class ChatState:
    mode: str = MODE_DEFAULT


# chat_id -> ChatState
CHAT_STATE: dict[int, ChatState] = {}


def get_state(chat_id: int) -> ChatState:
    st = CHAT_STATE.get(chat_id)
    if st is None:
        st = ChatState()
        CHAT_STATE[chat_id] = st
    return st


def get_mode(chat_id: int) -> str:
    return get_state(chat_id).mode


def set_mode(chat_id: int, mode: str) -> None:
    if mode not in (MODE_SHORT, MODE_DEFAULT, MODE_FULL):
        mode = MODE_DEFAULT
    get_state(chat_id).mode = mode


def reset_state(chat_id: int) -> None:
    CHAT_STATE.pop(chat_id, None)
