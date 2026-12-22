"""Free-only policy: the last line of defence before any request is sent.

Every model must pass ``FreePolicy.check`` immediately before a request. A model passes only if:
* it is an exact member of the verified static catalog, OR it is an OpenRouter model discovered
  live whose ID ends in ``:free`` AND whose published prices are all zero;
* it is not on the DENIED list;
* its provider is not disabled;
* non-production providers (Cohere trial keys, NVIDIA API catalog) are used only for the bot
  ADMIN's own requests, and only when AI_ALLOW_NONPRODUCTION=true. They never serve other users.

Nothing can widen this list from configuration: AI_EXTRA_MODELS can only add OpenRouter ``:free``
models that pass live price verification.
"""
from __future__ import annotations

from typing import Dict, FrozenSet, Iterable, List, Optional, Sequence, Tuple

from novamind.providers.catalog import PROVIDERS, STATIC_MODELS, denied_reason
from novamind.providers.types import ModelSpec, PaidModelRefused


class FreePolicy:
    def __init__(
        self,
        *,
        allow_nonproduction: bool = False,
        admin_id: Optional[int] = None,
        disabled: Iterable[str] = (),
    ):
        self.allow_nonproduction = allow_nonproduction
        self.admin_id = admin_id
        self.disabled: FrozenSet[str] = frozenset(d.strip().lower() for d in disabled if d.strip())
        self._static = frozenset(STATIC_MODELS)
        self._dynamic: Dict[str, ModelSpec] = {}

    # ------------------------------------------------------------------ registry
    @staticmethod
    def _valid_dynamic(spec: ModelSpec) -> bool:
        if not (spec.dynamic and spec.zero_price_verified and not denied_reason(spec.provider, spec.model_id)):
            return False
        if spec.provider == "openrouter":
            return spec.model_id.endswith(":free")
        if spec.provider == "freemodel":
            return bool(spec.model_id)
        return False

    def register_dynamic(self, specs: Iterable[ModelSpec], *, provider: Optional[str] = None) -> int:
        """Replace live-verified dynamic models (all or for a specific provider). Unverified specs are ignored."""
        verified: Dict[str, ModelSpec] = {}
        for spec in specs:
            if provider is not None and spec.provider != provider:
                continue
            if self._valid_dynamic(spec):
                verified[spec.key] = spec
        if provider is None:
            self._dynamic = verified
        else:
            kept = {k: s for k, s in self._dynamic.items() if s.provider != provider}
            kept.update(verified)
            self._dynamic = kept
        return len(verified)

    def all_models(self) -> List[ModelSpec]:
        """Every model that could ever be used (before provider/user restrictions)."""
        return sorted(
            list(self._static) + list(self._dynamic.values()),
            key=lambda s: (s.provider, -s.quality, s.model_id),
        )

    def find(self, key: str) -> Optional[ModelSpec]:
        for spec in self._static:
            if spec.key == key:
                return spec
        return self._dynamic.get(key)

    # ------------------------------------------------------------------ rules
    def provider_block_reason(self, provider: str, user_id: Optional[int]) -> Optional[str]:
        info = PROVIDERS.get(provider)
        if info is None:
            return "unknown provider"
        if provider in self.disabled:
            return "disabled by AI_DISABLED_PROVIDERS"
        if info.kind == "nonproduction":
            if not self.allow_nonproduction:
                return "non-production provider (AI_ALLOW_NONPRODUCTION is false)"
            if self.admin_id is None or user_id != self.admin_id:
                return "non-production provider: private testing by the admin only"
        return None

    def check(self, spec: ModelSpec, user_id: Optional[int] = None) -> None:
        """Raise PaidModelRefused unless this exact model may be used for this user."""
        if spec.provider not in PROVIDERS:
            raise PaidModelRefused(f"unknown provider '{spec.provider}'")
        reason = denied_reason(spec.provider, spec.model_id)
        if reason:
            raise PaidModelRefused(f"{spec.key} is denied: {reason}")
        blocked = self.provider_block_reason(spec.provider, user_id)
        if blocked:
            raise PaidModelRefused(f"{spec.provider} not allowed: {blocked}")
        if not (spec.source.startswith("https://") and spec.verified_on and spec.free_basis):
            raise PaidModelRefused(f"{spec.key} has no verified free-access source")
        if spec.dynamic:
            known = self._dynamic.get(spec.key)
            if (
                known is None
                or known != spec
                or not spec.zero_price_verified
                or spec.provider not in ("openrouter", "freemodel")
                or (spec.provider == "openrouter" and not spec.model_id.endswith(":free"))
            ):
                raise PaidModelRefused(f"{spec.key} is not a live-verified free model")
            return
        if spec not in self._static:
            raise PaidModelRefused(f"{spec.key} is not in the verified free-model allowlist")
        if spec.provider in ("openrouter", "freemodel"):  # defensive: static entries are never allowed
            raise PaidModelRefused(f"{spec.provider} models must be live-verified")

    def usable(self, spec: ModelSpec, user_id: Optional[int] = None) -> bool:
        try:
            self.check(spec, user_id)
            return True
        except PaidModelRefused:
            return False

    # ------------------------------------------------------------------ AI_EXTRA_MODELS
    def resolve_extra(self, entries: Sequence[str], verified_extra: Dict[str, ModelSpec]) -> Tuple[List[str], List[Tuple[str, str]]]:
        """Validate AI_EXTRA_MODELS entries. Only live-verified OpenRouter ':free' IDs are accepted."""
        accepted: List[str] = []
        rejected: List[Tuple[str, str]] = []
        for entry in entries:
            entry = entry.strip()
            if not entry:
                continue
            if not entry.startswith("openrouter:"):
                rejected.append((entry, "only OpenRouter ':free' models can be added, and only after live price verification; other providers publish no machine-checkable free flag"))
                continue
            model_id = entry[len("openrouter:"):]
            if not model_id.endswith(":free"):
                rejected.append((entry, "OpenRouter model IDs must end with ':free'"))
            elif f"openrouter:{model_id}" not in verified_extra:
                rejected.append((entry, "not found as a zero-price free model in OpenRouter's live model list"))
            else:
                accepted.append(f"openrouter:{model_id}")
        return accepted, rejected
