"""Async Nebius Token Factory + OpenRouter OpenAI-compatible client with spend caps and JSONL resume."""

from __future__ import annotations

import asyncio
import json
import logging
import os
from collections.abc import Awaitable, Callable, Iterable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import httpx

from competition.ft_gpt_oss.data.common import assert_general_purpose_model

logger = logging.getLogger(__name__)

PROVIDER_BASE_URLS: dict[str, str] = {
    "nebius": "https://api.tokenfactory.nebius.com/v1",
    "openrouter": "https://openrouter.ai/api/v1",
}
PROVIDER_KEY_ENVS: dict[str, str] = {
    "nebius": "NEBIUS_API_KEY",
    "openrouter": "OPENROUTER_API_KEY",
}

# Dec 2026 (input, output) USD per 1M tokens.
MODEL_PRICING_USD_PER_1M: dict[str, tuple[float, float]] = {
    "qwen/qwen3-30b-a3b-instruct-2507": (0.10, 0.30),
    "google/gemma-3-27b-it": (0.10, 0.30),
    "qwen/qwen3.8-27b": (0.45, 3.00),
    "deepseek-ai/deepseek-v4.1-flash-1017": (0.30, 1.20),
    "openai/gpt-6-luna": (0.10, 0.50),
    "anthropic/claude-haiku-5.5": (0.10, 0.50),
    "openai/gpt-6.1-terra": (1.00, 5.00),
    "openai/gpt-6.2-sol": (2.00, 10.00),
    "anthropic/claude-sonnet-5.5": (2.00, 10.00),
    "google/gemini-3.8-flash": (0.75, 3.75),
}


class BudgetCapExceededError(RuntimeError):
    """Raised when accumulated spend reaches the configured provider or stage cap."""


@dataclass
class SpendTracker:
    cap_usd: float
    spent_usd: float = 0.0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    calls: int = 0
    _lock: asyncio.Lock = field(default_factory=asyncio.Lock, repr=False)

    async def record(self, model: str, prompt_tokens: int, completion_tokens: int) -> float:
        in_rate, out_rate = MODEL_PRICING_USD_PER_1M.get(model.lower(), (0.50, 2.00))
        cost = (prompt_tokens * in_rate + completion_tokens * out_rate) / 1_000_000.0
        async with self._lock:
            self.prompt_tokens += prompt_tokens
            self.completion_tokens += completion_tokens
            self.calls += 1
            self.spent_usd += cost
            if self.cap_usd > 0.0 and self.spent_usd >= self.cap_usd:
                raise BudgetCapExceededError(
                    f"Spend ${self.spent_usd:.4f} reached cap ${self.cap_usd:.4f} after {self.calls} calls."
                )
        return cost


class ChatAPIClient:
    """Bounded-retry async chat-completions client for Nebius Token Factory and OpenRouter."""

    def __init__(
        self,
        provider: str,
        *,
        api_key: str | None = None,
        base_url: str | None = None,
        timeout_s: float = 90.0,
        max_retries: int = 4,
        tracker: SpendTracker | None = None,
    ) -> None:
        if provider not in PROVIDER_BASE_URLS:
            raise ValueError(f"Unknown provider {provider!r}; expected one of {sorted(PROVIDER_BASE_URLS)}.")
        key = api_key or os.environ.get(PROVIDER_KEY_ENVS[provider], "")
        if not key:
            raise RuntimeError(f"Missing API key: set {PROVIDER_KEY_ENVS[provider]} in environment.")
        self.provider = provider
        self.base_url = (base_url or PROVIDER_BASE_URLS[provider]).rstrip("/")
        self.max_retries = max_retries
        self.tracker = tracker
        headers = {"Authorization": f"Bearer {key}", "Content-Type": "application/json"}
        if provider == "openrouter":
            headers["HTTP-Referer"] = "https://huggingface.co/pinkmeme/gpt-oss-20b-decision"
            headers["X-Title"] = "ft-gpt-oss-decision"
        self._client = httpx.AsyncClient(headers=headers, timeout=timeout_s)

    async def __aenter__(self) -> ChatAPIClient:
        return self

    async def __aexit__(self, *exc: Any) -> None:
        await self._client.aclose()

    async def chat_completion(
        self,
        *,
        model: str,
        messages: list[dict[str, str]],
        max_tokens: int = 512,
        temperature: float = 0.0,
        logprobs: bool = False,
        top_logprobs: int | None = None,
        response_format: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        assert_general_purpose_model(model)
        payload: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": temperature,
        }
        if logprobs:
            payload["logprobs"] = True
            if top_logprobs is not None:
                payload["top_logprobs"] = top_logprobs
        if response_format is not None:
            payload["response_format"] = response_format

        last_err: Exception | None = None
        for attempt in range(self.max_retries):
            try:
                resp = await self._client.post(f"{self.base_url}/chat/completions", json=payload)
                if resp.status_code in (429, 500, 502, 503, 504):
                    raise httpx.HTTPStatusError(f"HTTP {resp.status_code}", request=resp.request, response=resp)
                resp.raise_for_status()
                data = resp.json()
                usage = data.get("usage") or {}
                if self.tracker is not None:
                    await self.tracker.record(
                        model,
                        int(usage.get("prompt_tokens") or 0),
                        int(usage.get("completion_tokens") or 0),
                    )
                return data
            except BudgetCapExceededError:
                raise
            except Exception as exc:
                last_err = exc
                if attempt + 1 < self.max_retries:
                    await asyncio.sleep(min(2.0**attempt, 16.0))
        raise RuntimeError(
            f"{self.provider}:{model} failed after {self.max_retries} attempts: {last_err}"
        ) from last_err


def extract_choice_text(response: Mapping[str, Any]) -> str:
    choices = response.get("choices") or []
    if not choices:
        return ""
    return str((choices[0].get("message") or {}).get("content") or "").strip()


def extract_first_token_logprobs(response: Mapping[str, Any]) -> dict[str, float]:
    """Extract ``{stripped_token: logprob}`` from the first generated token's ``top_logprobs``."""
    choices = response.get("choices") or []
    if not choices:
        return {}
    lp_content = (choices[0].get("logprobs") or {}).get("content") or []
    if not lp_content:
        return {}
    out: dict[str, float] = {}
    for entry in lp_content[0].get("top_logprobs") or []:
        tok = str(entry.get("token") or "").strip()
        if tok and tok not in out:
            out[tok] = float(entry["logprob"])
    return out


async def _run_batch_item(
    item: dict[str, Any],
    *,
    worker_fn: Callable[[dict[str, Any]], Awaitable[dict[str, Any] | None]],
    sem: asyncio.Semaphore,
    write_lock: asyncio.Lock,
    out_fh: Any,
    stats: dict[str, int],
) -> None:
    async with sem:
        try:
            result = await worker_fn(item)
        except BudgetCapExceededError:
            raise
        except Exception as exc:
            stats["errors"] += 1
            if stats["errors"] <= 3:
                logger.warning("Batch worker error for item %s: %s", item.get("id", "?"), exc)
            return
        if result is None:
            stats["skipped"] += 1
            return
        async with write_lock:
            out_fh.write(json.dumps(result, ensure_ascii=False) + "\n")
            out_fh.flush()
            stats["written"] += 1


async def run_resumable_batch(
    items: Iterable[dict[str, Any]],
    *,
    output_jsonl: Path,
    worker_fn: Callable[[dict[str, Any]], Awaitable[dict[str, Any] | None]],
    id_field: str = "id",
    concurrency: int = 16,
) -> dict[str, int]:
    """Execute ``worker_fn`` concurrently over ``items``, skipping IDs already present in ``output_jsonl``."""
    output_jsonl.parent.mkdir(parents=True, exist_ok=True)
    completed: set[str] = set()
    if output_jsonl.is_file():
        with output_jsonl.open("r", encoding="utf-8") as fh:
            for line in fh:
                raw = line.strip()
                if not raw:
                    continue
                rec = json.loads(raw)
                rid = str(rec.get(id_field) or "")
                if rid:
                    completed.add(rid)

    pending = [item for item in items if str(item.get(id_field) or "") not in completed]
    sem = asyncio.Semaphore(max(concurrency, 1))
    write_lock = asyncio.Lock()
    stats = {"already_done": len(completed), "written": 0, "skipped": 0, "errors": 0}

    with output_jsonl.open("a", encoding="utf-8") as out_fh:
        tasks = [
            asyncio.create_task(
                _run_batch_item(item, worker_fn=worker_fn, sem=sem, write_lock=write_lock, out_fh=out_fh, stats=stats)
            )
            for item in pending
        ]
        try:
            await asyncio.gather(*tasks)
        except BudgetCapExceededError:
            for task in tasks:
                if not task.done():
                    task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
    return stats
