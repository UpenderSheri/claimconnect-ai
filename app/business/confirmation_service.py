"""Single-use confirmation tokens bound to a session and a claim summary."""

import hashlib
import json
import secrets
from datetime import timedelta

from app.business import clock
from app.business.database import session_key

TOKEN_LIFETIME = timedelta(minutes=5)


def summary_digest(**summary) -> str:
    canonical = json.dumps(summary, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode()).hexdigest()


def _hash(token: str) -> str:
    return hashlib.sha256(token.encode()).hexdigest()


def invalidate_tokens(connection, session_id: str) -> None:
    connection.execute(
        "UPDATE confirmation_tokens SET invalidated_at = ?"
        " WHERE session_key = ? AND consumed_at IS NULL"
        " AND invalidated_at IS NULL",
        (clock.timestamp(clock.now_utc()), session_key(session_id)),
    )


def issue_token(connection, session_id: str, digest: str) -> str:
    """Replace any earlier token. Only the hash is stored."""
    invalidate_tokens(connection, session_id)
    token = secrets.token_urlsafe(32)
    connection.execute(
        "INSERT INTO confirmation_tokens"
        " (token_hash, session_key, summary_digest, expires_at)"
        " VALUES (?, ?, ?, ?)",
        (
            _hash(token),
            session_key(session_id),
            digest,
            clock.timestamp(clock.now_utc() + TOKEN_LIFETIME),
        ),
    )
    return token


def check_token(
    connection, session_id: str, token: str, digest: str
) -> str | None:
    """Return None if the token is valid, otherwise a failure code."""
    row = connection.execute(
        "SELECT * FROM confirmation_tokens"
        " WHERE token_hash = ? AND session_key = ?",
        (_hash(token), session_key(session_id)),
    ).fetchone()

    if row is None or row["invalidated_at"]:
        return "confirmation_invalid"
    if row["consumed_at"]:
        return "confirmation_used"
    if row["expires_at"] <= clock.timestamp(clock.now_utc()):
        return "confirmation_expired"
    if row["summary_digest"] != digest:
        return "confirmation_invalid"
    return None


def consume_token(connection, token: str) -> None:
    connection.execute(
        "UPDATE confirmation_tokens SET consumed_at = ? WHERE token_hash = ?",
        (clock.timestamp(clock.now_utc()), _hash(token)),
    )
