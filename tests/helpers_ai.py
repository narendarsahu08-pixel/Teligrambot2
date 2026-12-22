"""Fakes for the provider layer (no network)."""
from __future__ import annotations

from types import SimpleNamespace
from typing import Any, Dict, Optional

from novamind.providers.http import HttpResult


def res(status: int = 200, data: Any = None, headers: Optional[Dict[str, str]] = None, text: str = "") -> HttpResult:
    return HttpResult(status=status, headers={k.lower(): v for k, v in (headers or {}).items()}, data=data, text=text)


def openai_ok(text: str = "hello", prompt: int = 11, completion: int = 7, headers=None, content=None) -> HttpResult:
    message = {"role": "assistant", "content": text if content is None else content}
    return res(200, {"choices": [{"message": message, "finish_reason": "stop"}],
                     "usage": {"prompt_tokens": prompt, "completion_tokens": completion}}, headers)


def openai_err(status: int, message: str, headers=None, **extra) -> HttpResult:
    return res(status, {"error": {"message": message, **extra}}, headers)


class FakeHttp:
    """Scripted AsyncHttp. Items: HttpResult | Exception | callable(request) -> HttpResult/Exception."""

    def __init__(self, *items):
        self.queue = list(items) or [openai_ok()]
        self.requests = []

    async def request(self, method, url, *, headers=None, json=None, timeout=30.0):
        request = SimpleNamespace(method=method, url=url, headers=dict(headers or {}), json=json, timeout=timeout)
        self.requests.append(request)
        item = self.queue.pop(0) if len(self.queue) > 1 else self.queue[0]
        if callable(item):
            item = item(request)
        if isinstance(item, Exception):
            raise item
        return item

    @property
    def last(self):
        return self.requests[-1]


# --------------------------------------------------------------------------- router test kit
import asyncio  # noqa: E402
from datetime import datetime, timezone  # noqa: E402

from novamind.config import Config  # noqa: E402
from novamind.providers.adapters import Adapter, AdapterResult  # noqa: E402
from novamind.providers.catalog import PROVIDERS  # noqa: E402
from novamind.providers.policy import FreePolicy  # noqa: E402
from novamind.providers.quota import QuotaTracker  # noqa: E402
from novamind.providers.router import AIRouter  # noqa: E402
from novamind.providers.types import ProviderDown  # noqa: E402

T0 = datetime(2026, 11, 12, 12, 0, tzinfo=timezone.utc).timestamp()  # noon UTC, 04:00 Pacific


class Clock:
    def __init__(self, now: float = T0):
        self.now = now

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


class FakeAdapter(Adapter):
    """Scripted provider. script maps model_id (or '*') to a list of outcomes:
    None -> success, str -> success with that text, ProviderError -> raised."""

    def __init__(self, provider: str, script=None, log=None, state=None):
        super().__init__(PROVIDERS[provider], "fake-key", None, account_id="acc")
        self.script = {k: list(v) for k, v in (script or {}).items()}
        self.calls = []
        self.max_tokens = []
        self.log = log if log is not None else []
        self.state = state if state is not None else {"inflight": 0, "max": 0}

    async def chat(self, spec, messages, *, max_tokens, timeout):
        self.calls.append(spec.key)
        self.max_tokens.append(max_tokens)
        self.log.append(spec.key)
        self.state["inflight"] += 1
        self.state["max"] = max(self.state["max"], self.state["inflight"])
        try:
            await asyncio.sleep(0)
            queue = self.script.get(spec.model_id) or self.script.get("*") or [None]
            outcome = queue.pop(0) if len(queue) > 1 else queue[0]
            if isinstance(outcome, Exception):
                raise outcome
            return AdapterResult(text=outcome if isinstance(outcome, str) else f"answer from {spec.key}",
                                 input_tokens=10, output_tokens=5)
        finally:
            self.state["inflight"] -= 1


class Kit:
    pass


def make_router(providers=("groq",), *, scripts=None, clock=None, repo=None, config_kw=None, policy_kw=None, limits=None):
    kit = Kit()
    kit.clock = clock or Clock()
    kit.log, state = [], {"inflight": 0, "max": 0}
    kit.state = state
    kit.config = Config(groq_api_key="g", **(config_kw or {}))
    kit.policy = FreePolicy(**{"admin_id": kit.config.admin_id, "allow_nonproduction": kit.config.ai_allow_nonproduction,
                               "disabled": kit.config.ai_disabled_providers, **(policy_kw or {})})
    kit.adapters = {p: FakeAdapter(p, (scripts or {}).get(p), kit.log, state) for p in providers}
    kit.tracker = QuotaTracker(repo, limits=limits, clock=kit.clock)
    kit.router = AIRouter(kit.config, kit.policy, kit.adapters, kit.tracker, clock=kit.clock)
    return kit


def chat_messages(question="Tell me about autumn in Kyoto please"):
    return [{"role": "system", "content": "sys"}, {"role": "user", "content": question}]


def add_openrouter(kit, model_id="vendor/free-model:free"):
    """Register one live-verified OpenRouter free model plus a fake adapter for it."""
    from novamind.providers import discovery

    payload = {"data": [{"id": model_id, "name": "free-model", "context_length": 32000,
                         "pricing": {"prompt": "0", "completion": "0"}}]}
    defaults, _, _ = discovery.parse_models(payload, "2026-11-17")
    kit.policy.register_dynamic(defaults, provider="openrouter")
    kit.adapters["openrouter"] = FakeAdapter("openrouter", log=kit.log, state=kit.state)
    return defaults[0]


def add_freemodel(kit, model_id="deepseek-v4.1-flash-1017"):
    """Register one live-verified FreeModel.in free model plus a fake adapter for it."""
    from novamind.providers import discovery

    payload = {
        "data": [
            {
                "id": model_id,
                "name": "DeepSeek V4.1 Flash",
                "type": "chat",
                "context_window": 1000000,
                "pricing": {"input_per_1k": 0, "output_per_1k": 0},
            }
        ]
    }
    specs, _, _ = discovery.parse_freemodel_models(payload, "2026-12-22")
    kit.policy.register_dynamic(specs, provider="freemodel")
    kit.adapters["freemodel"] = FakeAdapter("freemodel", log=kit.log, state=kit.state)
    return specs[0]
