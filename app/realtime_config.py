"""OpenAI Realtime settings shared by the voice session and its metrics."""

import os

MODEL = "gpt-realtime-2.1"
DEFAULT_VOICE = "marin"
ALLOWED_VOICES = frozenset(
    {
        "alloy",
        "ash",
        "ballad",
        "cedar",
        "coral",
        "echo",
        "marin",
        "sage",
        "shimmer",
        "verse",
    }
)


def configured_voice() -> str:
    """Return the configured Realtime voice, falling back safely to default."""
    candidate = os.getenv("CLAIMCONNECT_VOICE", "").strip().lower()
    if candidate in ALLOWED_VOICES:
        return candidate
    return DEFAULT_VOICE
