"""Shared types for the multi-provider AI system."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import FrozenSet, List, Optional, Tuple


# --------------------------------------------------------------------------- errors
class ProviderError(Exception):
    """Base class. ``user_message`` is always safe to show to users."""

    def __init__(self, message: str = ""):
        super().__init__(message)
        self.message = message


class RateLimited(ProviderError):
    """HTTP 429 or an equivalent quota signal.

    scope: "minute" | "daily" | "monthly" | "unknown" (what window was exceeded).
    retry_after: seconds from now, when the provider told us.
    """

    def __init__(self, message: str = "", retry_after: Optional[float] = None, scope: str = "unknown"):
        super().__init__(message)
        self.retry_after = retry_after
        self.scope = scope


class ModelNotAvailable(ProviderError):
    """Model removed, not listed, or needs a paid plan for this account. Never retried."""


class AuthFailed(ProviderError):
    """The provider rejected our credentials."""


class ProviderDown(ProviderError):
    """Timeout, network failure or 5xx."""

    def __init__(self, message: str = "", *, per_model: bool = False):
        super().__init__(message)
        self.per_model = per_model


class BadRequest(ProviderError):
    """The provider rejected the request itself (for example, too long)."""


class ContentBlocked(ProviderError):
    """The provider's safety system blocked this prompt or reply."""


class PaidModelRefused(ProviderError):
    """Raised by the free-only policy. A request is NEVER sent when this is raised."""


# --------------------------------------------------------------------------- catalog types
@dataclass(frozen=True)
class ProviderLimits:
    """Published free-tier limits (None = the provider does not publish a number)."""

    rpm: Optional[int] = None
    rpd: Optional[int] = None
    rpmonth: Optional[int] = None
    tpm: Optional[int] = None
    tpd: Optional[int] = None
    neurons_per_day: Optional[int] = None
    scope: str = "model"  # "model": limits apply per model; "provider": shared by the account


@dataclass(frozen=True)
class ProviderInfo:
    name: str
    label: str
    kind: str                       # "standard" | "nonproduction"
    env_keys: Tuple[str, ...]
    base_url: str
    adapter: str                    # "openai" | "gemini" | "cohere" | "cloudflare"
    limits: ProviderLimits
    reset: str                      # "utc_daily" | "pacific_daily" | "utc_monthly"
    docs_url: str
    billing_advisory: str
    privacy_note: str = ""
    terms_note: str = ""
    list_models_url: str = ""
    limits_note: str = ""


@dataclass(frozen=True)
class ModelSpec:
    provider: str
    model_id: str
    label: str
    quality: int                    # 1-10 ranking hint (judgement, not a benchmark)
    speed: int                      # 1-10 ranking hint
    context: int                    # conservative planning value in tokens
    strengths: FrozenSet[str] = frozenset({"chat"})
    req_token_cap: Optional[int] = None   # max input+output tokens per request (e.g. tokens/min)
    status: str = "production"      # "production" | "preview"
    source: str = ""                # official page proving free access
    verified_on: str = ""           # date the source was read (YYYY-MM-DD)
    free_basis: str = ""            # what that page says, paraphrased
    dynamic: bool = False           # discovered live (OpenRouter) rather than listed statically
    zero_price_verified: bool = False
    min_max_tokens: Optional[int] = None  # reasoning models need a larger output budget to ever produce a visible answer

    @property
    def key(self) -> str:
        return f"{self.provider}:{self.model_id}"


# --------------------------------------------------------------------------- request/response types
@dataclass
class Attempt:
    provider: str
    model: str
    outcome: str                    # ok | rate_limited | unavailable | auth | down | bad_request | blocked | skipped
    detail: str = ""
    retry_at: float = 0.0           # epoch seconds when this model may work again (0 = unknown)


@dataclass
class UserPref:
    """A user's model choice. mode: default | auto | provider | model."""

    mode: str = "default"
    provider: Optional[str] = None
    model_key: Optional[str] = None
    fallback: bool = True


@dataclass
class AIResult:
    text: Optional[str] = None
    error: Optional[str] = None     # user-safe message when text is None
    provider: Optional[str] = None
    model: Optional[str] = None
    category: str = "chat"
    fallback_used: bool = False
    notice: Optional[str] = None    # shown to the user when something other than their choice answered
    attempts: List[Attempt] = field(default_factory=list)
