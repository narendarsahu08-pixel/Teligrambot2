"""Pure text helpers: LaTeX cleanup, identity fix and message splitting."""
from __future__ import annotations

import re
from typing import List

IDENTITY_Q = re.compile(
    r"(who are you|who made you|who created you|who built you|your name|"
    r"which model|what model|which company|are you (chat)?gpt|"
    r"tum kaun|aap kaun|tu kaun|tumhara naam|tera naam|aapka naam|"
    r"kisne banaya|kisne banaaya|tumhe kisne|tujhe kisne)",
    re.IGNORECASE,
)

_LATEX_SYMBOLS = {
    r"\neq": "≠",
    r"\notin": "∉",
    r"\in": "∈",
    r"\leq": "≤",
    r"\geq": "≥",
    r"\le": "≤",
    r"\ge": "≥",
    r"\times": "×",
    r"\cdot": "·",
    r"\pm": "±",
    r"\rightarrow": "→",
    r"\Rightarrow": "⇒",
    r"\Longrightarrow": "⟹",
    r"\infty": "∞",
    r"\pi": "π",
    r"\mathbb": "",
    r"\displaystyle": "",
    r"\qquad": "  ",
    r"\quad": " ",
}
_SUPERSCRIPTS = str.maketrans("0123456789+-=()n", "⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻⁼⁽⁾ⁿ")
_SUBSCRIPTS = str.maketrans("0123456789+-=()", "₀₁₂₃₄₅₆₇₈₉₊₋₌₍₎")


def clean_latex(text: str) -> str:
    """Convert common LaTeX math into clean, human-readable Unicode math."""
    # Square roots
    text = re.sub(r"\\sqrt\{([^{}]*)\}", r"√\1", text)
    text = re.sub(r"\\sqrt\s*([A-Za-z0-9]+)", r"√\1", text)

    # Fractions
    text = re.sub(r"\\frac\{([^{}]*)\}\{([^{}]*)\}", r"\1/\2", text)

    # Symbols (lookahead stops "\in" from eating "\infty", "\le" from eating "\left", ...)
    for latex, symbol in _LATEX_SYMBOLS.items():
        text = re.sub(re.escape(latex) + r"(?![A-Za-z])", symbol, text)

    # Superscripts and subscripts
    text = re.sub(r"\^\{([^{}]+)\}", lambda m: m.group(1).translate(_SUPERSCRIPTS), text)
    text = re.sub(r"\^([0-9+\-=()n]+)", lambda m: m.group(1).translate(_SUPERSCRIPTS), text)
    text = re.sub(r"_\{([^{}]+)\}", lambda m: m.group(1).translate(_SUBSCRIPTS), text)
    text = re.sub(r"_([0-9]+)", lambda m: m.group(1).translate(_SUBSCRIPTS), text)

    # \text{something} -> something
    text = re.sub(r"\\text\{([^{}]*)\}", r"\1", text)

    # Remove LaTeX math delimiters
    for delimiter in (r"\(", r"\)", r"\[", r"\]"):
        text = text.replace(delimiter, "")

    # Remove leftover common LaTeX commands
    text = re.sub(r"\\(?:mathrm|mathbf|mathit|textbf|textit)\{([^{}]*)\}", r"\1", text)

    # Remove Markdown headers
    text = re.sub(r"^#{1,6}\s*", "", text, flags=re.MULTILINE)

    return text.strip()


def fix_identity(text: str) -> str:
    """Safety net: the underlying model sometimes claims to be another assistant or vendor."""
    replacements = (
        (
            r"\b(?:made|created|built|developed|trained)\s+by\s+"
            r"(?:OpenAI|Google|Anthropic|Mistral(?:\s+AI)?|Meta|DeepSeek|Alibaba|Cohere|NVIDIA|xAI|Z\.ai)\b",
            "built by Naren",
        ),
        (r"\bChatGPT\b", "NovaMind AI"),
        (r"\bGPT-4\b", "NovaMind AI"),
        (r"\bGPT\b", "NovaMind AI"),
        (r"\bGemini\b", "NovaMind AI"),
        (r"\bClaude\b", "NovaMind AI"),
        (r"\bGrok\b", "NovaMind AI"),
        (r"\bDeepSeek\b", "NovaMind AI"),
        (r"\bMistral\b", "NovaMind AI"),
        (r"\bLlama\b", "NovaMind AI"),
        (r"\bQwen\b", "NovaMind AI"),
        (r"\bCommand\s+(?:A\+?|R\+?)\b", "NovaMind AI"),
        (r"\bNemotron\b", "NovaMind AI"),
        (r"\bOpenAI\b", "Naren"),
    )
    for pattern, replacement in replacements:
        text = re.sub(pattern, replacement, text, flags=re.IGNORECASE)
    return text


def split_message(text: str, max_len: int = 4000) -> List[str]:
    """Split text into chunks of at most ``max_len`` characters (Telegram's limit is 4096).

    Prefers to break at a newline when one is available in the second half of the window.
    """
    if not text:
        return ["(empty reply)"]
    chunks: List[str] = []
    rest = text
    while len(rest) > max_len:
        cut = rest.rfind("\n", 0, max_len)
        if cut < max_len // 2:
            cut, skip = max_len, 0
        else:
            skip = 1
        chunks.append(rest[:cut])
        rest = rest[cut + skip:]
    if rest:
        chunks.append(rest)
    return chunks or ["(empty reply)"]
