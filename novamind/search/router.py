"""Decide whether a chat message needs a live web search.

Two layers:
1. A small LLM "router" call that understands any language (English, Hindi, Hinglish...) and
   rewrites follow-up questions into standalone search queries.
2. Keyword heuristics as a safety net: they take over if the router is unavailable or returns
   garbage, and they override a "none" decision for unmistakably live topics (scores, weather,
   news, prices...).
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Dict, List, Optional

from novamind.search.tavily import TIME_RANGES, TOPICS, clean_text

ACTIONS = ("search", "reuse", "none")
MAX_ROUTED_CHARS = 500


@dataclass(frozen=True)
class Decision:
    action: str  # "search" | "reuse" | "none"
    query: str = ""
    topic: str = "general"
    time_range: Optional[str] = None
    source: str = "router"  # router | heuristic | override | force


_TRIVIAL = re.compile(
    r"^\s*(hi+|hello+|hey+|hlo|helo|yo|thanks?( you| u)?|thx|ok(ay)?|k|cool|nice|great|good (morning|night|evening|afternoon)"
    r"|bye|goodbye|namaste|shukriya|dhanyavad|haha+|lol)\s*[!.?]*\s*$",
    re.IGNORECASE,
)

# Broad: "this probably wants fresh information" (used when the router is unavailable).
_LIVE = re.compile(
    r"\b(today|tonight|yesterday|tomorrow|right now|currently|current|latest|newest|recent(ly)?|breaking|live|"
    r"news|headlines?|scores?|scorecard|wickets?|innings|ipl|cricket|matches|match|fixtures?|schedule|standings|"
    r"points table|weather|temperature|forecast|rain(ing)?|humidity|aqi|prices?|stocks?|share price|sensex|nifty|"
    r"bitcoin|crypto|exchange rate|who won|election|results?|trending|release date|launch(ed)?|updates?|"
    r"this (week|month|year|weekend)|aaj|abhi|kal|taaza|khabar|samachar|mausam|taapman|baarish|bhav|"
    r"kimat|keemat|kaun jeeta|kya hua)\b",
    re.IGNORECASE,
)

# Narrow and high-precision: overrides a router "none".
_STRONG = re.compile(
    r"\b(scores?|scorecard|live score|weather|forecast|temperature|news|headlines?|breaking|ipl|"
    r"today'?s|tonight|right now|latest|share price|stock price|sensex|nifty|bitcoin price|exchange rate|"
    r"who won|mausam|aaj ka|aaj ki|abhi|khabar|taaza|bhav|kaun jeeta)\b",
    re.IGNORECASE,
)

_NEWS_WORDS = re.compile(
    r"\b(news|headlines?|breaking|scores?|scorecard|match(es)?|ipl|cricket|election|khabar|samachar|kaun jeeta)\b",
    re.IGNORECASE,
)
_FINANCE_WORDS = re.compile(
    r"\b(price|stocks?|share|sensex|nifty|bitcoin|crypto|exchange rate|bhav|kimat|keemat)\b", re.IGNORECASE
)
_DAY_WORDS = re.compile(
    r"\b(today|tonight|now|live|scores?|scorecard|weather|forecast|breaking|aaj|abhi|mausam)\b", re.IGNORECASE
)


def is_trivial(text: str) -> bool:
    stripped = text.strip()
    return len(stripped) < 3 or bool(_TRIVIAL.match(stripped))


def looks_live(text: str) -> bool:
    return bool(_LIVE.search(text))


def strong_live(text: str) -> bool:
    return bool(_STRONG.search(text))


def fallback_decision(text: str, source: str = "heuristic") -> Decision:
    """Keyword-based decision: search for the message as written."""
    query = clean_text(text, 200)
    if _NEWS_WORDS.search(text):
        topic = "news"
    elif _FINANCE_WORDS.search(text):
        topic = "finance"
    else:
        topic = "general"
    time_range = "day" if _DAY_WORDS.search(text) else None
    return Decision("search", query, topic, time_range, source)


ROUTER_SYSTEM = (
    "You decide whether a chat message needs a LIVE web search. Today is {now} (UTC); the user's "
    "time zone is unknown.\n"
    "Reply with ONE JSON object and nothing else:\n"
    '{{"action": "search" | "reuse" | "none", "query": "<standalone search query>", '
    '"topic": "general" | "news" | "finance", "time_range": "day" | "week" | "month" | "year" | null}}\n'
    "Rules:\n"
    '- "search": anything that depends on current or recent facts: news, sports scores and schedules, '
    "weather, prices, stocks, crypto, exchange rates, who currently holds an office, product releases "
    "and specs, events, dates that may have changed, or facts you could easily get wrong.\n"
    '- "reuse": ONLY when the previous search results listed below already answer this follow-up.\n'
    '- "none": greetings, chit-chat, coding, math, writing, translation, advice, and explanations of '
    "timeless concepts.\n"
    "- Rewrite follow-ups into standalone queries using the conversation (resolve 'it', 'they', "
    "'that match'). Keep names and dates in the query.\n"
    '- topic: "news" for news, sports and events; "finance" for stocks, crypto and currency; else "general".\n'
    '- time_range: "day" for scores, weather and breaking news; "week" for recent news; "month" or "year" '
    "for 'latest' product info; otherwise null."
)


def build_router_messages(
    text: str,
    history: List[Dict[str, str]],
    last_search: Optional[Dict[str, Any]],
    now: datetime,
) -> List[Dict[str, str]]:
    lines: List[str] = []
    for message in history[-4:]:
        who = "User" if message.get("role") == "user" else "Assistant"
        lines.append(f"{who}: {clean_text(message.get('content'), 300)}")
    parts: List[str] = []
    if lines:
        parts.append("Recent conversation:\n" + "\n".join(lines))
    if last_search:
        titles = "; ".join(last_search.get("titles", [])[:5])
        parts.append(
            f"Previous web search ({last_search.get('age_minutes', 0)} min ago): "
            f"query={last_search.get('query', '')!r}; results: {titles}"
        )
    parts.append("New message: " + clean_text(text, MAX_ROUTED_CHARS))
    return [
        {"role": "system", "content": ROUTER_SYSTEM.format(now=now.strftime("%Y-%m-%d %H:%M"))},
        {"role": "user", "content": "\n\n".join(parts)},
    ]


def parse_router_output(raw: Optional[str], text: str) -> Optional[Decision]:
    """Parse the router's JSON. Returns None when the output is unusable."""
    if not raw:
        return None
    match = re.search(r"\{.*\}", raw, re.DOTALL)
    if not match:
        return None
    try:
        data = json.loads(match.group(0))
    except ValueError:
        return None
    if not isinstance(data, dict):
        return None
    action = str(data.get("action", "")).strip().lower()
    if action not in ACTIONS:
        return None
    query = clean_text(data.get("query"), 200)
    topic = str(data.get("topic") or "general").strip().lower()
    if topic not in TOPICS:
        topic = "general"
    time_range = data.get("time_range")
    time_range = str(time_range).strip().lower() if time_range else None
    if time_range not in TIME_RANGES:
        time_range = None
    if action in ("search", "reuse") and not query:
        query = clean_text(text, 200)
    if action == "none":
        query = ""
    return Decision(action, query, topic, time_range, "router")
