"""SQLite business database, separate from the LangGraph checkpoints."""

import hashlib
import os
import sqlite3
from contextlib import contextmanager
from pathlib import Path

from app.business import clock

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_PATH = PROJECT_ROOT / ".data" / "claimconnect_business.sqlite3"

SCHEMA = """
CREATE TABLE IF NOT EXISTS customers (
    customer_id   INTEGER PRIMARY KEY,
    first_name    TEXT NOT NULL,
    last_name     TEXT NOT NULL,
    date_of_birth TEXT NOT NULL,
    zip_code      TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS policies (
    policy_id         INTEGER PRIMARY KEY,
    policy_number     TEXT NOT NULL UNIQUE,
    status            TEXT NOT NULL
        CHECK (status IN ('active', 'expired', 'cancelled', 'lapsed')),
    effective_date    TEXT NOT NULL,
    expiration_date   TEXT NOT NULL,
    status_changed_on TEXT,
    CHECK (effective_date < expiration_date),
    CHECK (status NOT IN ('cancelled', 'lapsed')
           OR status_changed_on IS NOT NULL)
);

CREATE TABLE IF NOT EXISTS policy_customers (
    policy_id         INTEGER NOT NULL REFERENCES policies,
    customer_id       INTEGER NOT NULL REFERENCES customers,
    role              TEXT NOT NULL
        CHECK (role IN ('named_insured', 'listed_driver')),
    can_manage_claims INTEGER NOT NULL CHECK (can_manage_claims IN (0, 1)),
    PRIMARY KEY (policy_id, customer_id)
);

CREATE TABLE IF NOT EXISTS vehicles (
    vehicle_id INTEGER PRIMARY KEY,
    policy_id  INTEGER NOT NULL REFERENCES policies,
    year       INTEGER NOT NULL,
    make       TEXT NOT NULL,
    model      TEXT NOT NULL,
    active     INTEGER NOT NULL DEFAULT 1 CHECK (active IN (0, 1)),
    UNIQUE (vehicle_id, policy_id)
);

CREATE TABLE IF NOT EXISTS claims (
    claim_id               INTEGER PRIMARY KEY,
    claim_number           TEXT NOT NULL UNIQUE,
    session_key            TEXT NOT NULL UNIQUE,
    policy_id              INTEGER NOT NULL REFERENCES policies,
    vehicle_id             INTEGER NOT NULL,
    reported_by            INTEGER NOT NULL REFERENCES customers,
    incident_date          TEXT NOT NULL,
    incident_time          TEXT,
    location               TEXT NOT NULL,
    location_normalized    TEXT NOT NULL,
    incident_type          TEXT NOT NULL,
    description            TEXT NOT NULL,
    injuries_reported      INTEGER NOT NULL,
    other_vehicle_involved INTEGER NOT NULL,
    vehicle_drivable       INTEGER NOT NULL,
    police_report_number   TEXT,
    status                 TEXT NOT NULL CHECK (status IN (
        'submitted', 'in_progress', 'coverage_review',
        'duplicate_review', 'closed')),
    policy_in_force        INTEGER NOT NULL CHECK (policy_in_force IN (0, 1)),
    possible_duplicate_of  INTEGER REFERENCES claims (claim_id),
    created_at             TEXT NOT NULL,
    FOREIGN KEY (vehicle_id, policy_id)
        REFERENCES vehicles (vehicle_id, policy_id)
);

-- Not unique: one vehicle can have several accidents on one day.
CREATE INDEX IF NOT EXISTS claims_by_vehicle_date
    ON claims (vehicle_id, incident_date);

CREATE TABLE IF NOT EXISTS confirmation_tokens (
    token_hash     TEXT PRIMARY KEY,
    session_key    TEXT NOT NULL,
    summary_digest TEXT NOT NULL,
    expires_at     TEXT NOT NULL,
    consumed_at    TEXT,
    invalidated_at TEXT
);

CREATE INDEX IF NOT EXISTS tokens_by_session
    ON confirmation_tokens (session_key);

CREATE TABLE IF NOT EXISTS verification_attempts (
    attempt_id    INTEGER PRIMARY KEY,
    policy_number TEXT NOT NULL,
    succeeded     INTEGER NOT NULL,
    attempted_at  TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS attempts_by_policy
    ON verification_attempts (policy_number, attempted_at);

-- Holds no names, identity values, tokens or accident text.
CREATE TABLE IF NOT EXISTS audit_events (
    event_id    INTEGER PRIMARY KEY,
    session_key TEXT NOT NULL,
    event       TEXT NOT NULL,
    outcome     TEXT NOT NULL,
    created_at  TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS claim_photos (
    photo_id               INTEGER PRIMARY KEY,
    session_key            TEXT NOT NULL,
    claim_id               INTEGER REFERENCES claims (claim_id),
    policy_id              INTEGER NOT NULL REFERENCES policies,
    content_type           TEXT NOT NULL,
    file_size              INTEGER NOT NULL,
    storage_path           TEXT NOT NULL,
    analysis_status        TEXT NOT NULL CHECK (analysis_status IN (
        'analyzed', 'not_vehicle', 'pending_review')),
    severity_band          TEXT NOT NULL,
    damaged_areas_json     TEXT NOT NULL,
    observable_damage_json TEXT NOT NULL,
    image_quality_note     TEXT NOT NULL,
    spoken_summary         TEXT NOT NULL,
    created_at             TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS photos_by_session
    ON claim_photos (session_key, created_at);

CREATE TABLE IF NOT EXISTS photo_upload_reservations (
    reservation_id TEXT PRIMARY KEY,
    session_key    TEXT NOT NULL,
    created_at     TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS photo_reservations_by_session
    ON photo_upload_reservations (session_key, created_at);
"""


def database_path() -> Path:
    return Path(os.environ.get("CLAIMCONNECT_BUSINESS_DB") or DEFAULT_PATH)


def connect() -> sqlite3.Connection:
    # isolation_level=None: transactions are always explicit, see below.
    connection = sqlite3.connect(
        database_path(), timeout=30, isolation_level=None
    )
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA foreign_keys = ON")
    return connection


@contextmanager
def read():
    connection = connect()
    try:
        yield connection
    finally:
        connection.close()


@contextmanager
def transaction():
    """Take the write lock first, so checks and writes are atomic."""
    connection = connect()
    try:
        connection.execute("BEGIN IMMEDIATE")
        yield connection
        connection.execute("COMMIT")
    except BaseException:
        if connection.in_transaction:
            connection.execute("ROLLBACK")
        raise
    finally:
        connection.close()


def init_db() -> None:
    database_path().parent.mkdir(parents=True, exist_ok=True)
    with read() as connection:
        connection.executescript(SCHEMA)


def session_key(session_id: str) -> str:
    """The session ID grants access, so only its hash is stored here."""
    return hashlib.sha256(session_id.encode()).hexdigest()


def audit(connection, session_id: str, event: str, outcome: str) -> None:
    connection.execute(
        "INSERT INTO audit_events (session_key, event, outcome, created_at)"
        " VALUES (?, ?, ?, ?)",
        (
            session_key(session_id),
            event,
            outcome,
            clock.timestamp(clock.now_utc()),
        ),
    )
