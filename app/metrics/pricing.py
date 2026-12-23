"""Configurable OpenAI Realtime prices.

Prices come from pricing.json, or the file named by CLAIMCONNECT_PRICING_FILE.
A model without a complete, valid entry has no price: nothing is guessed.
"""

import json
import logging
import os
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from pathlib import Path

logger = logging.getLogger("uvicorn.error")

DEFAULT_FILE = Path(__file__).with_name("pricing.json")
MILLION = Decimal(1_000_000)

REQUIRED_RATES = {
    "input": ("text", "audio", "image"),
    "cached_input": ("text", "audio", "image"),
    "output": ("text", "audio"),
}


@dataclass(frozen=True)
class Pricing:
    source: str
    verified_on: str
    rates: dict  # {"input": {"text": Decimal, ...}, ...} per million tokens

    def cost(self, kind: str, modality: str, tokens: int) -> Decimal:
        return self.rates[kind][modality] * tokens / MILLION


def _rate(value) -> Decimal:
    # Text, not a JSON number, so that no rate passes through a float.
    if not isinstance(value, str):
        raise ValueError("rates must be text")
    rate = Decimal(value)
    if not rate.is_finite() or rate < 0:
        raise ValueError("rates must be zero or more")
    return rate


def load_pricing(model: str) -> Pricing | None:
    path = Path(os.environ.get("CLAIMCONNECT_PRICING_FILE") or DEFAULT_FILE)
    try:
        entry = json.loads(path.read_text(encoding="utf-8"))["models"].get(
            model
        )
        if entry is None:
            return None
        if entry["currency"] != "USD":
            raise ValueError("only USD is supported")
        return Pricing(
            source=str(entry["source"]),
            verified_on=str(entry["verified_on"]),
            rates={
                kind: {
                    modality: _rate(entry["per_million_tokens"][kind][modality])
                    for modality in modalities
                }
                for kind, modalities in REQUIRED_RATES.items()
            },
        )
    except (
        OSError, ValueError, KeyError, TypeError, AttributeError,
        InvalidOperation,
    ) as error:
        # A pricing mistake must never affect a call.
        logger.warning("Pricing unavailable: %s", type(error).__name__)
        return None
