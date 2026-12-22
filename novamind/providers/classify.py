"""Cheap, offline request classification and token estimation (no extra API calls)."""
from __future__ import annotations

import re
from typing import Mapping, Sequence

_CODE = re.compile(
    r"(```|\b(def|class|function|import|const|regex|traceback|stack trace|compile|compiler|debug|bug|python|javascript|"
    r"typescript|java|c\+\+|html|css|sql|bash|shell|script|code|coding|api|json|yaml|docker|git)\b|\berror:)",
    re.IGNORECASE,
)
_REASONING = re.compile(
    r"(\b(prove|proof|solve|calculate|derive|equation|integral|probability|step by step|step-by-step|logic|puzzle|"
    r"explain why|why does|analy[sz]e|optimi[sz]e|algorithm|math|maths)\b|[0-9]\s*[\+\-\*/\^=]\s*[0-9])",
    re.IGNORECASE,
)

LONG_REQUEST_TOKENS = 6000


def estimate_tokens(messages: Sequence[Mapping[str, str]]) -> int:
    """Rough token estimate (about 3.5 characters per token, plus per-message overhead)."""
    return int(sum(len(m.get("content", "")) for m in messages) / 3.5) + 6 * len(messages) + 8


def classify(text: str, estimated_tokens: int = 0) -> str:
    """One of: long | code | reasoning | quick | chat."""
    if estimated_tokens > LONG_REQUEST_TOKENS:
        return "long"
    if _CODE.search(text):
        return "code"
    if _REASONING.search(text):
        return "reasoning"
    if len(text.split()) <= 6 and len(text) < 60:
        return "quick"
    return "chat"
