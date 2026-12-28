"""Usage metrics for one voice conversation (Realtime + server-side Vision).

This module knows nothing about browsers, HTTP, claims or customers. A voice
channel reports what happened and reads a snapshot: the browser does so
through app/api/metrics_api.py, and a Twilio Media Streams bridge can call
the same methods with the `response.done` events it receives itself. Server
side Vision calls record their OpenAI Chat Completions usage into the same
conversation metrics so combined token usage and estimated costs stay visible
in one dashboard.

Every method may be called again with the same ID without counting twice.
"""

import time
from collections import OrderedDict
from dataclasses import dataclass
from decimal import Decimal
from threading import RLock
from typing import Callable

from app.metrics.pricing import Pricing

INPUT_MODALITIES = ("text", "audio", "image")
OUTPUT_MODALITIES = ("text", "audio")

MAX_TOKENS = 10_000_000
MAX_ITEMS = 2_000
MAX_CONVERSATIONS = 200


def _count(value) -> int | None:
    if isinstance(value, bool) or not isinstance(value, int):
        return None
    return value if 0 <= value <= MAX_TOKENS else None


def _section(value) -> dict:
    return value if isinstance(value, dict) else {}


def _split(total: int | None, parts: dict) -> dict | None:
    """Complete breakdown of a total, or None if it does not add up.

    A part that was not reported is zero only if the others prove it.
    """
    known = {name: value or 0 for name, value in parts.items()}
    if total is None or sum(known.values()) != total:
        return None
    return known


@dataclass(frozen=True)
class Usage:
    """Token counts from one response. None means OpenAI did not report it.

    Cached tokens are included in the input counts, not added to them.
    """

    input_total: int | None
    output_total: int | None
    total: int | None
    cached_total: int | None
    input: dict
    cached: dict
    output: dict

    @classmethod
    def from_openai(cls, usage) -> "Usage | None":
        if not isinstance(usage, dict) or not usage:
            return None

        details = _section(usage.get("input_token_details"))
        cached = _section(details.get("cached_tokens_details"))
        output = _section(usage.get("output_token_details"))

        def read(section, modalities):
            return {
                name: _count(section.get(f"{name}_tokens"))
                for name in modalities
            }

        input_total = _count(usage.get("input_tokens"))
        output_total = _count(usage.get("output_tokens"))
        total = _count(usage.get("total_tokens"))
        if total is None and None not in (input_total, output_total):
            total = input_total + output_total

        return cls(
            input_total=input_total,
            output_total=output_total,
            total=total,
            cached_total=_count(details.get("cached_tokens")),
            input=read(details, INPUT_MODALITIES),
            cached=read(cached, INPUT_MODALITIES),
            output=read(output, OUTPUT_MODALITIES),
        )

    @classmethod
    def from_chat_completion(cls, usage) -> "Usage | None":
        """Parse OpenAI Chat Completions usage (used by server-side Vision)."""
        if not isinstance(usage, dict) or not usage:
            return None

        prompt_tokens = _count(usage.get("prompt_tokens"))
        completion_tokens = _count(usage.get("completion_tokens"))
        if prompt_tokens is None or completion_tokens is None:
            return None

        total_tokens = _count(usage.get("total_tokens"))
        if total_tokens is None:
            total_tokens = prompt_tokens + completion_tokens
        elif total_tokens != prompt_tokens + completion_tokens:
            return None

        raw_details = usage.get("prompt_tokens_details")
        if raw_details is None:
            cached_tokens = 0
        elif isinstance(raw_details, dict):
            if "cached_tokens" not in raw_details or raw_details["cached_tokens"] is None:
                cached_tokens = 0
            else:
                cached_tokens = _count(raw_details.get("cached_tokens"))
                if cached_tokens is None:
                    return None
        else:
            return None

        if cached_tokens > prompt_tokens:
            return None

        return cls(
            input_total=prompt_tokens,
            output_total=completion_tokens,
            total=total_tokens,
            cached_total=cached_tokens,
            input={"text": prompt_tokens, "audio": 0, "image": 0},
            cached={"text": cached_tokens, "audio": 0, "image": 0},
            output={"text": completion_tokens, "audio": 0},
        )

    def billable(self) -> dict | None:
        """Tokens per price, or None if any count is missing or unclear."""
        total_input = _split(self.input_total, self.input)
        output = _split(self.output_total, self.output)
        cached = _split(self.cached_total, self.cached)

        if total_input is None or output is None or cached is None:
            return None
        if any(cached[name] > total_input[name] for name in cached):
            return None
        return {
            "input": {
                name: total_input[name] - cached[name] for name in cached
            },
            "cached_input": cached,
            "output": output,
        }


def _sum(values) -> int | None:
    known = [value for value in values if value is not None]
    return sum(known) if known else None


def _price_usage(pricing: Pricing, billable: dict) -> Decimal:
    return sum(
        (
            pricing.cost(kind, modality, tokens)
            for kind in ("input", "cached_input", "output")
            for modality, tokens in billable[kind].items()
        ),
        Decimal(0),
    )


class ConversationMetrics:
    def __init__(
        self,
        model: str,
        pricing: Pricing | None,
        clock: Callable[[], float] = time.monotonic,
    ):
        self._model = model
        self._pricing = pricing
        self._clock = clock
        self._started_at = clock()
        self._ended_at = None
        self._responses = {}  # response ID -> None, or (status, Usage | None)
        self._tools = {}  # call ID -> None, True or False
        self._vision = {}  # call ID -> (model, status, Usage | None, Pricing | None)
        self._claim_created = False

    def _has_room(self, items: dict, key: str) -> bool:
        return key in items or len(items) < MAX_ITEMS

    def response_started(self, response_id: str) -> None:
        if self._has_room(self._responses, response_id):
            self._responses.setdefault(response_id, None)

    def response_finished(self, response_id: str, status: str, usage) -> None:
        if not self._has_room(self._responses, response_id):
            return
        previous = self._responses.get(response_id)
        # The first usage report wins. A repeat can only fill a gap.
        if previous is None:
            self._responses[response_id] = (status, Usage.from_openai(usage))
        elif previous[1] is None:
            self._responses[response_id] = (
                previous[0],
                Usage.from_openai(usage),
            )

    def vision_finished(
        self,
        call_id: str,
        model: str,
        status: str,
        usage,
        pricing: Pricing | None,
    ) -> None:
        """Record one server-side OpenAI Vision call (idempotent by call_id)."""
        if not self._has_room(self._vision, call_id):
            return
        parsed = Usage.from_chat_completion(usage)
        previous = self._vision.get(call_id)
        if previous is None:
            self._vision[call_id] = (model, status, parsed, pricing)
        elif previous[2] is None and parsed is not None:
            self._vision[call_id] = (
                previous[0],
                previous[1],
                parsed,
                pricing or previous[3],
            )

    def tool_started(self, call_id: str) -> None:
        if self._has_room(self._tools, call_id):
            self._tools.setdefault(call_id, None)

    def tool_finished(
        self, call_id: str, success: bool, claim_created: bool = False
    ) -> None:
        if not self._has_room(self._tools, call_id):
            return
        if self._tools.get(call_id) is None:
            self._tools[call_id] = success
            self._claim_created |= success and claim_created

    def end(self) -> None:
        if self._ended_at is None:
            self._ended_at = self._clock()

    def _vision_summary(self) -> tuple[dict, Decimal | None, str | None, Pricing | None]:
        entries = list(self._vision.values())
        if not entries:
            return (
                {
                    "calls": 0,
                    "completed": 0,
                    "failed": 0,
                    "incomplete_usage": 0,
                    "model": None,
                    "tokens": {
                        "input": None,
                        "cached": None,
                        "output": None,
                        "total": None,
                    },
                    "cost": {"status": "none"},
                },
                None,
                None,
                None,
            )

        completed = sum(status == "completed" for _, status, _, _ in entries)
        failed = len(entries) - completed
        usages = [usage for _, _, usage, _ in entries if usage is not None]
        billables = [
            (model, usage.billable() if usage is not None else None, pr)
            for model, _, usage, pr in entries
        ]
        incomplete = sum(b is None for _, b, _ in billables)
        missing_price_model = next(
            (model for model, _, pr in billables if pr is None), None
        )
        last_model = entries[-1][0]

        vision_tokens = {
            "input": _sum(u.input_total for u in usages),
            "cached": _sum(u.cached_total for u in usages),
            "output": _sum(u.output_total for u in usages),
            "total": _sum(u.total for u in usages),
        }

        if missing_price_model is not None:
            reason = f"No verified price for Vision model {missing_price_model}."
            cost_dict = {"status": "unavailable", "reason": reason}
            vision_amount = None
            first_pricing = None
        elif incomplete:
            reason = f"Usage details are missing for {incomplete} Vision call(s)."
            cost_dict = {"status": "unavailable", "reason": reason}
            vision_amount = None
            first_pricing = None
        else:
            vision_amount = sum(
                (_price_usage(pr, b) for _, b, pr in billables),
                Decimal(0),
            )
            first_pricing = entries[-1][3]
            verified_on = min(pr.verified_on for _, _, pr in billables)
            cost_dict = {
                "status": "estimated",
                "currency": "USD",
                "amount": f"{vision_amount:.6f}",
                "price_source": first_pricing.source,
                "prices_verified_on": verified_on,
            }
            reason = None

        return (
            {
                "calls": len(entries),
                "completed": completed,
                "failed": failed,
                "incomplete_usage": incomplete,
                "model": last_model,
                "tokens": vision_tokens,
                "cost": cost_dict,
            },
            vision_amount,
            reason,
            first_pricing,
        )

    def snapshot(self) -> dict:
        finished = [r for r in self._responses.values() if r is not None]
        unfinished = len(self._responses) - len(finished)
        completed = sum(status == "completed" for status, _ in finished)
        interrupted = sum(status == "cancelled" for status, _ in finished)
        usages = [usage for _, usage in finished if usage is not None]
        billable = [usage.billable() for usage in usages]
        incomplete = len(finished) - sum(b is not None for b in billable)
        tools = list(self._tools.values())

        vision_info, vision_amount, vision_err, vision_pricing = (
            self._vision_summary()
        )
        v_tokens = vision_info["tokens"]

        def total(section, name):
            return _sum(getattr(usage, section)[name] for usage in usages)

        combined_input = _sum([_sum(u.input_total for u in usages), v_tokens["input"]])
        combined_cached = _sum([_sum(u.cached_total for u in usages), v_tokens["cached"]])
        combined_output = _sum([_sum(u.output_total for u in usages), v_tokens["output"]])
        combined_total = _sum([_sum(u.total for u in usages), v_tokens["total"]])

        return {
            "model": self._model,
            "ended": self._ended_at is not None,
            "duration_seconds": round(
                (
                    self._clock()
                    if self._ended_at is None
                    else self._ended_at
                )
                - self._started_at,
                1,
            ),
            "responses": {
                "completed": completed,
                "interrupted": interrupted,
                "other": len(finished) - completed - interrupted,
                "unfinished": unfinished,
                "incomplete_usage": incomplete,
            },
            "tokens": {
                "input": combined_input,
                "input_text": total("input", "text"),
                "input_audio": total("input", "audio"),
                "cached": combined_cached,
                "cached_text": total("cached", "text"),
                "cached_audio": total("cached", "audio"),
                "output": combined_output,
                "output_text": total("output", "text"),
                "output_audio": total("output", "audio"),
                "total": combined_total,
            },
            "vision": vision_info,
            "function_calls": {
                "total": len(tools),
                "succeeded": tools.count(True),
                "failed": tools.count(False),
                "unfinished": tools.count(None),
            },
            "claim_created": self._claim_created,
            "cost": self._cost(
                billable,
                len(finished),
                incomplete,
                unfinished,
                vision_amount=vision_amount,
                vision_err=vision_err,
                vision_pricing=vision_pricing,
                has_vision=vision_info["calls"] > 0,
            ),
        }

    def _cost(
        self,
        billable,
        finished,
        incomplete,
        unfinished,
        *,
        vision_amount: Decimal | None = None,
        vision_err: str | None = None,
        vision_pricing: Pricing | None = None,
        has_vision: bool = False,
    ) -> dict:
        def unavailable(reason):
            return {"status": "unavailable", "reason": reason}

        if not has_vision:
            if self._pricing is None:
                return unavailable("No verified price for this model.")
            if not finished:
                return unavailable("No usage reported yet.")
            if incomplete:
                return unavailable(
                    f"Usage details are missing for {incomplete} response(s)."
                )
            if self._ended_at is not None and unfinished:
                return unavailable(
                    f"The call ended before {unfinished} response(s) "
                    "reported usage."
                )

            parts = {
                kind: sum(
                    (
                        self._pricing.cost(kind, modality, tokens)
                        for response in billable
                        for modality, tokens in response[kind].items()
                    ),
                    Decimal(0),
                )
                for kind in ("input", "cached_input", "output")
            }
            return {
                "status": "estimated",
                "currency": "USD",
                "amount": f"{sum(parts.values()):.6f}",
                "breakdown": {k: f"{v:.6f}" for k, v in parts.items()},
                "price_source": self._pricing.source,
                "prices_verified_on": self._pricing.verified_on,
            }

        # Combined Realtime + Vision cost calculation
        if vision_err is not None:
            return unavailable(vision_err)

        if finished > 0:
            if self._pricing is None:
                return unavailable("No verified price for this model.")
            if incomplete:
                return unavailable(
                    f"Usage details are missing for {incomplete} response(s)."
                )
            if self._ended_at is not None and unfinished:
                return unavailable(
                    f"The call ended before {unfinished} response(s) "
                    "reported usage."
                )
            parts = {
                kind: sum(
                    (
                        self._pricing.cost(kind, modality, tokens)
                        for response in billable
                        for modality, tokens in response[kind].items()
                    ),
                    Decimal(0),
                )
                for kind in ("input", "cached_input", "output")
            }
            total_amount = sum(parts.values(), Decimal(0)) + (
                vision_amount or Decimal(0)
            )
            verified_on = min(
                self._pricing.verified_on,
                vision_pricing.verified_on if vision_pricing else self._pricing.verified_on,
            )
            breakdown = {k: f"{v:.6f}" for k, v in parts.items()}
            breakdown["vision"] = f"{(vision_amount or Decimal(0)):.6f}"
            return {
                "status": "estimated",
                "currency": "USD",
                "amount": f"{total_amount:.6f}",
                "breakdown": breakdown,
                "price_source": self._pricing.source,
                "prices_verified_on": verified_on,
            }

        # Only Vision calls so far (no Realtime responses finished yet)
        if self._ended_at is not None and unfinished:
            return unavailable(
                f"The call ended before {unfinished} response(s) "
                "reported usage."
            )
        amount = vision_amount or Decimal(0)
        return {
            "status": "estimated",
            "currency": "USD",
            "amount": f"{amount:.6f}",
            "breakdown": {
                "input": "0.000000",
                "cached_input": "0.000000",
                "output": "0.000000",
                "vision": f"{amount:.6f}",
            },
            "price_source": vision_pricing.source if vision_pricing else "",
            "prices_verified_on": (
                vision_pricing.verified_on if vision_pricing else ""
            ),
        }


class MetricsStore:
    """Recent conversations, in memory only. The oldest are dropped."""

    def __init__(self, limit: int = MAX_CONVERSATIONS):
        self.lock = RLock()
        self._limit = limit
        self._items = OrderedDict()

    def start(
        self, key: str, create: Callable[[], ConversationMetrics]
    ) -> ConversationMetrics:
        """Starting the same conversation again keeps its metrics."""
        with self.lock:
            if key not in self._items:
                self._items[key] = create()
                while len(self._items) > self._limit:
                    self._items.popitem(last=False)
            return self._items[key]

    def get(self, key: str) -> ConversationMetrics | None:
        with self.lock:
            return self._items.get(key)
