"""Synthetic demonstration data. No record describes a real person.

Policy dates are relative to the day of seeding, so the scenarios stay
usable. Rebuild them with: python -m app.business.seed_data --reset
"""

import argparse
from datetime import date, timedelta

from app.business import clock
from app.business.claim_service import normalize_location
from app.business.database import database_path, init_db, transaction

# customer_id, first name, last name, date of birth, ZIP
CUSTOMERS = [
    (1, "Maria", "Lopez", "1985-04-12", "60601"),
    (2, "James", "Carter", "1978-09-30", "60614"),
    (3, "Priya", "Shah", "1990-01-25", "60540"),
    (4, "Daniel", "Kim", "1996-07-08", "60201"),
    (5, "Emily", "Johnson", "1969-11-17", "60302"),
]

# policy_id, number, status, then days from seeding:
# effective, expiration, status change
POLICIES = [
    (1, "CC-100001", "active", -120, 245, None),
    (2, "CC-100002", "active", -90, 275, None),
    (3, "CC-100003", "lapsed", -200, 165, -30),
    (4, "CC-100004", "cancelled", -150, 215, -20),
    (5, "CC-100005", "expired", -395, -30, None),
]

# policy_id, customer_id, role, can_manage_claims
POLICY_CUSTOMERS = [
    (1, 1, "named_insured", 1),
    (1, 4, "listed_driver", 0),
    (2, 2, "named_insured", 1),
    (3, 3, "named_insured", 1),
    (4, 4, "named_insured", 1),
    (5, 5, "named_insured", 1),
]

# vehicle_id, policy_id, year, make, model
VEHICLES = [
    (1, 1, 2022, "Toyota", "Camry"),
    (2, 1, 2020, "Honda", "CR-V"),
    (3, 2, 2021, "Subaru", "Outback"),
    (4, 3, 2019, "Nissan", "Altima"),
    (5, 4, 2023, "Hyundai", "Tucson"),
    (6, 5, 2018, "Ford", "Escape"),
]

EXISTING_CLAIM_NUMBER = "CLM-200001"
EXISTING_CLAIM_DAYS_AGO = 10
EXISTING_CLAIM_TIME = "09:30"
EXISTING_CLAIM_LOCATION = "Lake Street and Oak Park Avenue"

TABLES_CHILD_FIRST = [
    "audit_events",
    "verification_attempts",
    "confirmation_tokens",
    "photo_upload_reservations",
    "claim_photos",
    "claims",
    "vehicles",
    "policy_customers",
    "policies",
    "customers",
]


def _insert_all(connection, today: date) -> None:
    def day(offset):
        if offset is None:
            return None
        return (today + timedelta(days=offset)).isoformat()

    connection.executemany(
        "INSERT INTO customers VALUES (?, ?, ?, ?, ?)", CUSTOMERS
    )
    connection.executemany(
        "INSERT INTO policies VALUES (?, ?, ?, ?, ?, ?)",
        [
            (policy_id, number, status, day(start), day(end), day(changed))
            for policy_id, number, status, start, end, changed in POLICIES
        ],
    )
    connection.executemany(
        "INSERT INTO policy_customers VALUES (?, ?, ?, ?)", POLICY_CUSTOMERS
    )
    connection.executemany(
        "INSERT INTO vehicles (vehicle_id, policy_id, year, make, model)"
        " VALUES (?, ?, ?, ?, ?)",
        VEHICLES,
    )
    connection.execute(
        "INSERT INTO claims (claim_number, session_key, policy_id,"
        " vehicle_id, reported_by, incident_date, incident_time, location,"
        " location_normalized, incident_type, description,"
        " injuries_reported, other_vehicle_involved, vehicle_drivable,"
        " status, policy_in_force, created_at)"
        " VALUES (?, 'synthetic-seed', 2, 3, 2, ?, ?, ?, ?, 'collision',"
        " 'Rear bumper damaged at a traffic light.', 0, 1, 1,"
        " 'in_progress', 1, ?)",
        (
            EXISTING_CLAIM_NUMBER,
            day(-EXISTING_CLAIM_DAYS_AGO),
            EXISTING_CLAIM_TIME,
            EXISTING_CLAIM_LOCATION,
            normalize_location(EXISTING_CLAIM_LOCATION),
            clock.timestamp(clock.now_utc()),
        ),
    )


def seed_if_empty(today: date | None = None) -> bool:
    with transaction() as connection:
        if connection.execute("SELECT 1 FROM customers").fetchone():
            return False
        _insert_all(connection, today or clock.today())
        return True


def reset(today: date | None = None) -> None:
    """Delete every business record, including created claims, and reseed."""
    with transaction() as connection:
        for table in TABLES_CHILD_FIRST:
            connection.execute(f"DELETE FROM {table}")
        _insert_all(connection, today or clock.today())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--reset",
        action="store_true",
        help="delete all business records and restore the demo data",
    )
    options = parser.parse_args()

    init_db()
    if options.reset:
        reset()
        print(f"Demo data restored in {database_path()}")
    elif seed_if_empty():
        print(f"Demo data created in {database_path()}")
    else:
        print("Demo data already exists. Use --reset to restore it.")
