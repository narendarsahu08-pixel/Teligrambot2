"""Provider adapters (all calls are async and go through ``AsyncHttp``).

* ``OpenAICompatAdapter`` - Groq, Mistral, SambaNova, NVIDIA, OpenRouter, Z.ai (+ small subclasses
  for each provider's quirks).
* ``GeminiAdapter``       - Google's native ``generateContent`` API (the OpenAI shim lacks Gemini's
  error details, safety blocks and thought parts).
* ``CohereAdapter``       - Cohere's native v2 Chat API (typed content blocks, trial-key errors).
* ``CloudflareAdapter``   - Workers AI (Cloudflare error codes, Neuron accounting).

Every adapter sends plain chat requests only: no tools, no grounding, no priority/flex/batch tiers,
nothing that could be billed separately. HTTP failures are mapped to the typed errors in
``types.py`` so the router can react correctly (rate limit vs. dead model vs. outage).
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set

from novamind.providers.catalog import CF_NEURON_RATES, CF_NEURON_UPPER_BOUND
from novamind.providers.http import AsyncHttp, HttpError, HttpResult, HttpTimeout
from novamind.providers.types import (
    AuthFailed,
    BadRequest,
    ContentBlocked,
    ModelNotAvailable,
    ModelSpec,
    ProviderDown,
    ProviderInfo,
    RateLimited,
)

Message = Dict[str, str]


# --------------------------------------------------------------------------- results
@dataclass
class RateInfo:
    """Quota information a provider REPORTED in response headers. Absent fields stay None."""

    requests_remaining: Optional[int] = None
    requests_limit: Optional[int] = None
    requests_scope: Optional[str] = None   # "day" | "minute" | None (unknown)
    tokens_remaining: Optional[int] = None
    tokens_limit: Optional[int] = None
    tokens_scope: Optional[str] = None
    reset_seconds: Optional[float] = None

    def empty(self) -> bool:
        return all(v is None for v in (self.requests_remaining, self.requests_limit, self.tokens_remaining, self.tokens_limit))


@dataclass
class AdapterResult:
    text: str
    input_tokens: Optional[int] = None
    output_tokens: Optional[int] = None
    rate: Optional[RateInfo] = None
    est_neurons: Optional[int] = None


# --------------------------------------------------------------------------- helpers
_THINK = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
_DAILY = re.compile(r"(per day|requests per day|tokens per day|\bRPD\b|\bTPD\b|daily|per-day|free-models-per-day)", re.IGNORECASE)
_MONTHLY = re.compile(r"(per month|monthly|/\s*month|trial key)", re.IGNORECASE)
_MINUTE = re.compile(r"(per minute|\bRPM\b|\bTPM\b|per-minute|requests per second|too many requests)", re.IGNORECASE)
_GONE = re.compile(r"(decommission|not found|does not exist|no longer|deprecat|unknown model|no such model|no endpoints found|invalid model)", re.IGNORECASE)
_DURATION = re.compile(r"(?:(\d+(?:\.\d+)?)h)?(?:(\d+(?:\.\d+)?)m(?!s))?(?:(\d+(?:\.\d+)?)s)?(?:(\d+(?:\.\d+)?)ms)?$")


def strip_reasoning(text: str) -> str:
    return _THINK.sub("", text or "").strip()


def parse_duration(value: Any) -> Optional[float]:
    """'2m59.56s' | '34s' | '1h2m' | '500ms' | '12' -> seconds."""
    if value is None:
        return None
    raw = str(value).strip().lower()
    if not raw:
        return None
    try:
        return float(raw)
    except ValueError:
        pass
    match = _DURATION.match(raw)
    if not match or not any(match.groups()):
        return None
    hours, minutes, seconds, millis = (float(g) if g else 0.0 for g in match.groups())
    return hours * 3600 + minutes * 60 + seconds + millis / 1000.0


def _int(value: Any) -> Optional[int]:
    try:
        return int(float(str(value)))
    except (TypeError, ValueError):
        return None


def parse_rate_headers(headers: Mapping[str, str], *, requests_scope: Optional[str] = None, tokens_scope: Optional[str] = None) -> Optional[RateInfo]:
    """Read ``x-ratelimit-*`` headers. Only values the provider actually sent are returned."""
    info = RateInfo(requests_scope=requests_scope, tokens_scope=tokens_scope)
    for name, value in headers.items():
        if "ratelimit" not in name:
            continue
        daily = name.endswith("-day") or "-day-" in name
        is_token = "token" in name
        is_request = "request" in name or not is_token
        if "remaining" in name and is_request:
            if "request" in name or info.requests_remaining is None:
                info.requests_remaining = _int(value)
                if daily:
                    info.requests_scope = "day"
        elif "limit" in name and is_request and "remaining" not in name and "reset" not in name:
            if "request" in name or info.requests_limit is None:
                info.requests_limit = _int(value)
                if daily:
                    info.requests_scope = "day"
        elif "remaining" in name and is_token:
            info.tokens_remaining = _int(value)
        elif "limit" in name and is_token and "remaining" not in name and "reset" not in name:
            info.tokens_limit = _int(value)
        elif "reset" in name and is_request:
            if "request" in name or info.reset_seconds is None:
                info.reset_seconds = parse_duration(value)
    return None if info.empty() else info


def retry_after_seconds(headers: Mapping[str, str]) -> Optional[float]:
    value = headers.get("retry-after")
    if value is None:
        return None
    try:
        return max(0.0, float(value))
    except ValueError:
        return None


def error_message(data: Any, fallback: str = "") -> str:
    """Pull a human-readable message out of the usual error body shapes."""
    msg = ""
    if isinstance(data, dict):
        err = data.get("error")
        if isinstance(err, dict):
            msg = str(err.get("message") or "")
        elif isinstance(err, str):
            msg = err
        if not msg:
            msg = str(data.get("message") or data.get("detail") or data.get("title") or "")
        if not msg and isinstance(data.get("errors"), list) and data["errors"]:
            first = data["errors"][0]
            msg = str(first.get("message") if isinstance(first, dict) else first)
    elif isinstance(data, list) and data and isinstance(data[0], dict):  # Gemini sometimes wraps errors in a list
        return error_message(data[0], fallback)
    return (msg or fallback)[:300]


def _scope_from_message(message: str) -> str:
    if _MONTHLY.search(message):
        return "monthly"
    if _DAILY.search(message):
        return "daily"
    if _MINUTE.search(message):
        return "minute"
    return "unknown"


def _content_text(content: Any) -> str:
    """OpenAI-style message content: a string, or a list of typed parts."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for part in content:
            if isinstance(part, dict) and part.get("type") in (None, "text", "output_text") and isinstance(part.get("text"), str):
                parts.append(part["text"])
            elif isinstance(part, str):
                parts.append(part)
        return "".join(parts)
    return ""


# --------------------------------------------------------------------------- base
class Adapter:
    def __init__(self, info: ProviderInfo, api_key: str, http: AsyncHttp, *, account_id: Optional[str] = None):
        self.info = info
        self._key = api_key
        self._http = http
        self._account_id = account_id

    @property
    def name(self) -> str:
        return self.info.name

    # ------------------------------------------------------------------ public API
    async def chat(self, spec: ModelSpec, messages: Sequence[Message], *, max_tokens: int, timeout: float) -> AdapterResult:
        raise NotImplementedError

    async def list_model_ids(self, timeout: float = 15.0) -> Optional[Set[str]]:
        """IDs the provider currently serves, or None when it has no list endpoint / the call fails."""
        return None

    # ------------------------------------------------------------------ shared plumbing
    async def _send(self, method: str, url: str, headers: Dict[str, str], body: Any, timeout: float) -> HttpResult:
        try:
            return await self._http.request(method, url, headers=headers, json=body, timeout=timeout)
        except HttpTimeout as exc:
            raise ProviderDown("the provider timed out") from exc
        except HttpError as exc:
            raise ProviderDown(f"connection problem ({exc})") from exc

    def _raise_for_status(self, result: HttpResult) -> None:
        status = result.status
        if 200 <= status < 300:
            return
        message = error_message(result.data, result.text)
        if status == 401:
            raise AuthFailed(message or "invalid credentials")
        if status == 402:
            raise ModelNotAvailable(message or "payment required: this model/account needs billing, skipped")
        if status == 403:
            self._forbidden(result, message)
        if status in (404, 410):
            raise ModelNotAvailable(message or "model not found")
        if status == 429:
            self._rate_limited(result, message)
        if status in (400, 413, 422):
            if _GONE.search(message):
                raise ModelNotAvailable(message)
            raise BadRequest(message or f"rejected the request (HTTP {status})")
        if status >= 500 or status in (408, 425):
            raise ProviderDown(message or f"server error (HTTP {status})")
        raise BadRequest(message or f"unexpected response (HTTP {status})")

    def _forbidden(self, result: HttpResult, message: str) -> None:
        if re.search(r"(paid|upgrade|plan|billing|subscription|not available for your|access to (this )?model)", message, re.IGNORECASE):
            raise ModelNotAvailable(message)
        raise AuthFailed(message or "forbidden")

    def _rate_limited(self, result: HttpResult, message: str) -> None:
        raise RateLimited(
            message or "rate limited",
            retry_after=retry_after_seconds(result.headers),
            scope=_scope_from_message(message),
        )


# --------------------------------------------------------------------------- OpenAI-compatible family
class OpenAICompatAdapter(Adapter):
    """POST {base}/chat/completions with a Bearer key."""

    requests_scope: Optional[str] = None
    tokens_scope: Optional[str] = None

    def _headers(self) -> Dict[str, str]:
        return {"Authorization": f"Bearer {self._key}", "Content-Type": "application/json"}

    def _payload(self, spec: ModelSpec, messages: Sequence[Message], max_tokens: int) -> Dict[str, Any]:
        return {"model": spec.model_id, "messages": list(messages), "max_tokens": max_tokens}

    def _url(self) -> str:
        return self.info.base_url.rstrip("/") + "/chat/completions"

    async def chat(self, spec: ModelSpec, messages: Sequence[Message], *, max_tokens: int, timeout: float) -> AdapterResult:
        result = await self._send("POST", self._url(), self._headers(), self._payload(spec, messages, max_tokens), timeout)
        self._raise_for_status(result)
        return self._parse(result)

    def _parse(self, result: HttpResult) -> AdapterResult:
        data = result.data
        try:
            choice = data["choices"][0]
            text = strip_reasoning(_content_text(choice["message"].get("content")))
        except (KeyError, IndexError, TypeError, AttributeError):
            raise ProviderDown("unexpected response format") from None
        if not text:
            if choice.get("finish_reason") == "content_filter":
                raise ContentBlocked("the provider's content filter blocked the reply")
            message = choice.get("message") or {}
            if message.get("reasoning_content") or message.get("reasoning"):
                # Reasoning models can use the whole token budget on hidden thinking. Reasoning text is never shown.
                raise ProviderDown("the model used its whole token budget on reasoning and produced no answer", per_model=True)
            raise ProviderDown("the model returned an empty reply", per_model=True)
        usage = data.get("usage") if isinstance(data.get("usage"), dict) else {}
        return AdapterResult(
            text=text,
            input_tokens=_int(usage.get("prompt_tokens")),
            output_tokens=_int(usage.get("completion_tokens")),
            rate=parse_rate_headers(result.headers, requests_scope=self.requests_scope, tokens_scope=self.tokens_scope),
        )

    async def list_model_ids(self, timeout: float = 15.0) -> Optional[Set[str]]:
        if not self.info.list_models_url:
            return None
        try:
            result = await self._http.request("GET", self.info.list_models_url, headers=self._headers(), timeout=timeout)
        except HttpError:
            return None
        if result.status != 200 or not isinstance(result.data, dict) or not isinstance(result.data.get("data"), list):
            return None
        return {str(i["id"]) for i in result.data["data"] if isinstance(i, dict) and "id" in i}


class GroqAdapter(OpenAICompatAdapter):
    # Groq's x-ratelimit-*-requests headers describe the DAILY request limit; *-tokens describe tokens per MINUTE.
    requests_scope = "day"
    tokens_scope = "minute"


class SambaNovaAdapter(OpenAICompatAdapter):
    pass


class MistralAdapter(OpenAICompatAdapter):
    pass


class NvidiaAdapter(OpenAICompatAdapter):
    pass


class ZaiAdapter(OpenAICompatAdapter):
    """Z.ai (GLM). Error bodies carry numeric business codes; mapping below is best-effort."""

    def _rate_limited(self, result: HttpResult, message: str) -> None:
        code = ""
        if isinstance(result.data, dict) and isinstance(result.data.get("error"), dict):
            code = str(result.data["error"].get("code") or "")
        scope = "daily" if code in ("1308", "1309", "1310") else _scope_from_message(message)
        raise RateLimited(message or "rate limited", retry_after=retry_after_seconds(result.headers), scope=scope)

    def _raise_for_status(self, result: HttpResult) -> None:
        if isinstance(result.data, dict) and isinstance(result.data.get("error"), dict):
            if str(result.data["error"].get("code") or "") == "1113":  # insufficient balance: model is not free for this account
                raise ModelNotAvailable("this model needs account balance, skipped")
        super()._raise_for_status(result)


class OpenRouterAdapter(OpenAICompatAdapter):
    def _headers(self) -> Dict[str, str]:
        headers = super()._headers()
        headers["X-Title"] = "NovaMind AI"
        return headers

    def _raise_for_status(self, result: HttpResult) -> None:
        if result.status == 402:
            # A negative balance blocks even free models; no billing is ever activated by this bot.
            raise AuthFailed("OpenRouter account has insufficient/negative credit balance")
        super()._raise_for_status(result)

    def _rate_limited(self, result: HttpResult, message: str) -> None:
        retry = retry_after_seconds(result.headers)
        reset = result.headers.get("x-ratelimit-reset")  # epoch milliseconds
        raw = ""
        if isinstance(result.data, dict) and isinstance(result.data.get("error"), dict):
            raw = str(result.data["error"].get("metadata") or "")
        scope = _scope_from_message(f"{message} {raw}")
        if retry is None and reset:
            try:
                import time
                retry = max(0.0, float(reset) / 1000.0 - time.time())
            except ValueError:
                retry = None
        raise RateLimited(message or "rate limited", retry_after=retry, scope=scope)

    async def key_info(self, timeout: float = 15.0) -> Optional[Dict[str, Any]]:
        """GET /key: credit usage for this API key (used only for the billing advisory)."""
        try:
            result = await self._http.request("GET", self.info.base_url.rstrip("/") + "/key", headers=self._headers(), timeout=timeout)
        except HttpError:
            return None
        if result.status != 200 or not isinstance(result.data, dict):
            return None
        data = result.data.get("data")
        return data if isinstance(data, dict) else None

    async def fetch_models_payload(self, timeout: float = 20.0) -> Any:
        try:
            result = await self._http.request("GET", self.info.list_models_url, headers=self._headers(), timeout=timeout)
        except HttpError:
            return None
        return result.data if result.status == 200 else None


class FreeModelAdapter(OpenAICompatAdapter):
    """FreeModel.in OpenAI-compatible gateway (https://freemodel.in/v1)."""

    requests_scope = "minute"
    tokens_scope = "minute"

    @staticmethod
    def _error_code(result: HttpResult) -> str:
        if isinstance(result.data, dict) and isinstance(result.data.get("error"), dict):
            return str(result.data["error"].get("code") or "").strip().lower()
        return ""

    def _raise_for_status(self, result: HttpResult) -> None:
        if 200 <= result.status < 300:
            return
        code = self._error_code(result)
        message = error_message(result.data, result.text)
        if result.status == 402:
            if code == "prompt_exceeds_quota":
                raise ModelNotAvailable(message or "prompt exceeds FreeModel remaining token allowance, skipped")
            raise RateLimited(message or "FreeModel monthly free token allowance exhausted", scope="monthly")
        if result.status == 403:
            if code == "upgrade_required":
                raise ModelNotAvailable(message or "model requires a paid FreeModel plan, skipped")
            if code in ("telegram_verification_required", "insufficient_scope", "key_paused"):
                raise AuthFailed(message or f"FreeModel access rejected ({code})")
        super()._raise_for_status(result)

    def _rate_limited(self, result: HttpResult, message: str) -> None:
        retry = retry_after_seconds(result.headers)
        reset = result.headers.get("x-ratelimit-reset")
        if retry is None and reset:
            try:
                import time

                val = float(reset)
                retry = max(0.0, val - time.time()) if val > 1_000_000_000 else max(0.0, val)
            except ValueError:
                retry = None
        scope = "monthly" if _MONTHLY.search(message) else "minute"
        raise RateLimited(message or "rate limited", retry_after=retry, scope=scope)

    async def fetch_models_payload(self, timeout: float = 20.0) -> Any:
        try:
            result = await self._http.request("GET", self.info.list_models_url, headers=self._headers(), timeout=timeout)
        except HttpError:
            return None
        return result.data if result.status == 200 else None


# --------------------------------------------------------------------------- Gemini (native API)
def _gemini_contents(messages: Sequence[Message]):
    system_parts: List[str] = []
    contents: List[Dict[str, Any]] = []
    for message in messages:
        role, text = message.get("role"), message.get("content", "")
        if role == "system":
            system_parts.append(text)
            continue
        gemini_role = "model" if role == "assistant" else "user"
        if contents and contents[-1]["role"] == gemini_role:
            contents[-1]["parts"][0]["text"] += "\n\n" + text
        else:
            contents.append({"role": gemini_role, "parts": [{"text": text}]})
    if not contents or contents[0]["role"] != "user":
        contents.insert(0, {"role": "user", "parts": [{"text": "(conversation continues)"}]})
    return "\n\n".join(system_parts), contents


class GeminiAdapter(Adapter):
    def _headers(self) -> Dict[str, str]:
        return {"x-goog-api-key": self._key, "Content-Type": "application/json"}

    async def chat(self, spec: ModelSpec, messages: Sequence[Message], *, max_tokens: int, timeout: float) -> AdapterResult:
        system, contents = _gemini_contents(messages)
        body: Dict[str, Any] = {"contents": contents, "generationConfig": {"maxOutputTokens": max_tokens}}
        if system:
            body["systemInstruction"] = {"parts": [{"text": system}]}
        url = f"{self.info.base_url.rstrip('/')}/models/{spec.model_id}:generateContent"
        result = await self._send("POST", url, self._headers(), body, timeout)
        self._raise_for_status(result)
        return self._parse(result)

    def _parse(self, result: HttpResult) -> AdapterResult:
        data = result.data
        if not isinstance(data, dict):
            raise ProviderDown("unexpected response format")
        feedback = data.get("promptFeedback")
        if isinstance(feedback, dict) and feedback.get("blockReason"):
            raise ContentBlocked("the prompt was blocked by Google's safety system")
        try:
            candidate = data["candidates"][0]
        except (KeyError, IndexError, TypeError):
            raise ProviderDown("the model returned no candidates") from None
        parts = (candidate.get("content") or {}).get("parts") or []
        text = "".join(p.get("text", "") for p in parts if isinstance(p, dict) and not p.get("thought"))
        text = strip_reasoning(text)
        if not text:
            if candidate.get("finishReason") in ("SAFETY", "PROHIBITED_CONTENT", "BLOCKLIST", "RECITATION", "SPII"):
                raise ContentBlocked("the reply was blocked by Google's safety system")
            raise ProviderDown("the model returned an empty reply", per_model=True)
        usage = data.get("usageMetadata") if isinstance(data.get("usageMetadata"), dict) else {}
        return AdapterResult(
            text=text,
            input_tokens=_int(usage.get("promptTokenCount")),
            output_tokens=_int(usage.get("candidatesTokenCount")),
        )

    def _raise_for_status(self, result: HttpResult) -> None:
        if 200 <= result.status < 300:
            return
        message = error_message(result.data, result.text)
        if result.status == 400 and re.search(r"api key", message, re.IGNORECASE):
            raise AuthFailed("Gemini API key not valid")
        super()._raise_for_status(result)

    def _rate_limited(self, result: HttpResult, message: str) -> None:
        # "limit: 0" means this model has NO free quota for the project: treat as not available.
        if re.search(r"limit:\s*0\b", message):
            raise ModelNotAvailable("this model has no free-tier quota for the project, skipped")
        retry = retry_after_seconds(result.headers)
        scope = "unknown"
        data = result.data[0] if isinstance(result.data, list) and result.data else result.data
        details = ((data or {}).get("error") or {}).get("details") if isinstance(data, dict) else None
        for detail in details or []:
            if not isinstance(detail, dict):
                continue
            if "retryDelay" in detail and retry is None:
                retry = parse_duration(detail["retryDelay"])
            for violation in detail.get("violations") or []:
                quota = f"{violation.get('quotaId', '')} {violation.get('quotaMetric', '')}"
                if re.search(r"PerDay", quota):
                    scope = "daily"
                elif re.search(r"PerMinute", quota) and scope != "daily":
                    scope = "minute"
        if scope == "unknown":
            scope = _scope_from_message(message)
        raise RateLimited(message or "rate limited", retry_after=retry, scope=scope)

    async def list_model_ids(self, timeout: float = 15.0) -> Optional[Set[str]]:
        from urllib.parse import quote

        ids: Set[str] = set()
        page_token: Optional[str] = None
        for _ in range(5):
            url = self.info.list_models_url + "?pageSize=200"
            if page_token:
                url += f"&pageToken={quote(page_token)}"
            try:
                result = await self._http.request("GET", url, headers=self._headers(), timeout=timeout)
            except HttpError:
                return None
            if result.status != 200 or not isinstance(result.data, dict) or not isinstance(result.data.get("models"), list):
                return None
            ids.update(
                str(m["name"]).replace("models/", "", 1)
                for m in result.data["models"]
                if isinstance(m, dict) and "name" in m
            )
            page_token = result.data.get("nextPageToken")
            if not page_token:
                break
        return ids


# --------------------------------------------------------------------------- Cohere (native v2 Chat API)
class CohereAdapter(Adapter):
    def _headers(self) -> Dict[str, str]:
        return {"Authorization": f"Bearer {self._key}", "Content-Type": "application/json", "Accept": "application/json"}

    async def chat(self, spec: ModelSpec, messages: Sequence[Message], *, max_tokens: int, timeout: float) -> AdapterResult:
        body = {"model": spec.model_id, "messages": list(messages), "max_tokens": max_tokens}
        result = await self._send("POST", self.info.base_url.rstrip("/") + "/chat", self._headers(), body, timeout)
        self._raise_for_status(result)
        data = result.data
        try:
            blocks = data["message"]["content"]
        except (KeyError, TypeError):
            raise ProviderDown("unexpected response format") from None
        text = "".join(
            b.get("text", "") for b in blocks if isinstance(b, dict) and b.get("type", "text") == "text"
        ) if isinstance(blocks, list) else str(blocks or "")
        text = strip_reasoning(text)
        if not text:
            raise ProviderDown("the model returned an empty reply", per_model=True)
        tokens = ((data.get("usage") or {}).get("tokens") or {}) if isinstance(data, dict) else {}
        return AdapterResult(text=text, input_tokens=_int(tokens.get("input_tokens")), output_tokens=_int(tokens.get("output_tokens")))

    def _rate_limited(self, result: HttpResult, message: str) -> None:
        scope = "monthly" if re.search(r"(trial key|api calls\s*/\s*month|per month|monthly)", message, re.IGNORECASE) else "minute"
        raise RateLimited(message or "rate limited", retry_after=retry_after_seconds(result.headers), scope=scope)


# --------------------------------------------------------------------------- Cloudflare Workers AI
def estimate_neurons(model_id: str, input_tokens: Optional[int], output_tokens: Optional[int]) -> int:
    """Estimated Neurons for one request using published per-million-token rates.

    Models without a known rate use a conservative upper bound so the local daily cap errs on the
    safe side. This is an ESTIMATE; Cloudflare's dashboard is the source of truth.
    """
    rate_in, rate_out = CF_NEURON_RATES.get(model_id, CF_NEURON_UPPER_BOUND)
    return int(((input_tokens or 0) * rate_in + (output_tokens or 0) * rate_out) / 1_000_000) + 1


class CloudflareAdapter(Adapter):
    """Workers AI through the official REST endpoint ``.../accounts/{ACCOUNT_ID}/ai/run/{MODEL_ID}``.

    Cloudflare's own error codes are mapped (3036 daily allocation used, 5035 paid-plan model, 3040 capacity),
    and Neurons are estimated locally. The model ID (for example ``@cf/meta/llama-3.1-8b-instruct``) goes in the
    URL path with its slashes kept; the body carries ``messages`` and ``max_tokens``.
    """

    def _headers(self) -> Dict[str, str]:
        return {"Authorization": f"Bearer {self._key}", "Content-Type": "application/json"}

    def _url(self, model_id: str) -> str:
        return f"{self.info.base_url.rstrip('/')}/{self._account_id}/ai/run/{model_id}"

    async def chat(self, spec: ModelSpec, messages: Sequence[Message], *, max_tokens: int, timeout: float) -> AdapterResult:
        if not self._account_id:
            raise AuthFailed("CLOUDFLARE_ACCOUNT_ID is not set")
        body = {"messages": list(messages), "max_tokens": max_tokens}
        result = await self._send("POST", self._url(spec.model_id), self._headers(), body, timeout)
        self._raise_for_status(result)
        return self._parse(spec, result)

    def _error_codes(self, data: Any) -> List[int]:
        codes: List[int] = []
        if isinstance(data, dict):
            for err in data.get("errors") or []:
                if isinstance(err, dict) and _int(err.get("code")) is not None:
                    codes.append(_int(err.get("code")))  # type: ignore[arg-type]
            err = data.get("error")
            if isinstance(err, dict) and _int(err.get("code")) is not None:
                codes.append(_int(err.get("code")))  # type: ignore[arg-type]
        return codes

    def _raise_for_status(self, result: HttpResult) -> None:
        if 200 <= result.status < 300:
            return
        codes = self._error_codes(result.data)
        message = error_message(result.data, result.text)
        if 3036 in codes:  # daily free allocation used up (resets 00:00 UTC)
            raise RateLimited(message or "daily free Neuron allocation used up", retry_after=retry_after_seconds(result.headers), scope="daily")
        if 5035 in codes or 5007 in codes:  # model needs Workers Paid / model does not exist
            raise ModelNotAvailable(message or "model needs the Workers Paid plan or does not exist, skipped")
        if 3040 in codes:  # temporary capacity problem
            raise ProviderDown(message or "Cloudflare is out of capacity for this model")
        if result.status in (401, 403) and any(c in codes for c in (10000, 9109, 7003, 7000)):
            raise AuthFailed(message or "invalid Cloudflare token/account")
        super()._raise_for_status(result)

    def _forbidden(self, result: HttpResult, message: str) -> None:
        # On the Workers Free plan, paid-only models answer 403: skip them, never retry.
        if re.search(r"(paid|plan|upgrade|billing|not available)", message, re.IGNORECASE):
            raise ModelNotAvailable(message)
        raise AuthFailed(message or "forbidden")

    def _parse(self, spec: ModelSpec, result: HttpResult) -> AdapterResult:
        data = result.data
        if not isinstance(data, dict):
            raise ProviderDown("unexpected response format")
        body = data["result"] if isinstance(data.get("result"), dict) else data
        text = ""
        usage = body.get("usage") if isinstance(body.get("usage"), dict) else data.get("usage") if isinstance(data.get("usage"), dict) else {}
        try:
            if isinstance(body.get("choices"), list) and body["choices"]:
                text = _content_text(body["choices"][0]["message"].get("content"))
            elif isinstance(body.get("response"), str):
                text = body["response"]
        except (KeyError, TypeError, AttributeError):
            raise ProviderDown("unexpected response format") from None
        text = strip_reasoning(text)
        if not text:
            raise ProviderDown("the model returned an empty reply", per_model=True)
        tin, tout = _int(usage.get("prompt_tokens")), _int(usage.get("completion_tokens"))
        return AdapterResult(text=text, input_tokens=tin, output_tokens=tout, est_neurons=estimate_neurons(spec.model_id, tin, tout))


# --------------------------------------------------------------------------- factory
_CLASSES = {
    "groq": GroqAdapter,
    "sambanova": SambaNovaAdapter,
    "mistral": MistralAdapter,
    "nvidia": NvidiaAdapter,
    "zai": ZaiAdapter,
    "openrouter": OpenRouterAdapter,
    "freemodel": FreeModelAdapter,
    "gemini": GeminiAdapter,
    "cohere": CohereAdapter,
    "cloudflare": CloudflareAdapter,
}


def build_adapters(credentials: Mapping[str, Mapping[str, str]], http: AsyncHttp) -> Dict[str, Adapter]:
    """One adapter per provider whose credentials are ALL present."""
    from novamind.providers.catalog import PROVIDERS

    adapters: Dict[str, Adapter] = {}
    for name, info in PROVIDERS.items():
        creds = credentials.get(name)
        if not creds or not all(creds.get(k) for k in info.env_keys):
            continue
        key = creds[info.env_keys[0]]
        account = creds.get("CLOUDFLARE_ACCOUNT_ID") if name == "cloudflare" else None
        adapters[name] = _CLASSES[name](info, key, http, account_id=account)
    return adapters
