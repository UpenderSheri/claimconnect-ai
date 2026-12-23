"""Policy validity, authorization and insured vehicles."""

from datetime import date


def policy_in_force(policy, on: date) -> bool:
    """Whether the policy was in force on a date, whatever its status today.

    This is a date check only. It is not a coverage decision.
    """
    if not (
        date.fromisoformat(policy["effective_date"])
        <= on
        < date.fromisoformat(policy["expiration_date"])
    ):
        return False

    if policy["status"] in ("cancelled", "lapsed"):
        return on < date.fromisoformat(policy["status_changed_on"])

    return True


def get_policy(connection, policy_id: int):
    return connection.execute(
        "SELECT * FROM policies WHERE policy_id = ?", (policy_id,)
    ).fetchone()


def can_manage_claims(connection, policy_id: int, customer_id: int) -> bool:
    row = connection.execute(
        "SELECT can_manage_claims FROM policy_customers"
        " WHERE policy_id = ? AND customer_id = ?",
        (policy_id, customer_id),
    ).fetchone()
    return bool(row and row["can_manage_claims"])


def vehicle_name(vehicle) -> str:
    return f"{vehicle['year']} {vehicle['make']} {vehicle['model']}"


def list_active_vehicles(connection, policy_id: int) -> list[dict]:
    """Insured vehicles, with a reference that is only valid per policy."""
    rows = connection.execute(
        "SELECT * FROM vehicles WHERE policy_id = ? AND active = 1"
        " ORDER BY vehicle_id",
        (policy_id,),
    ).fetchall()
    return [
        {
            "vehicle_ref": f"vehicle_{position}",
            "vehicle": vehicle_name(row),
            "vehicle_id": row["vehicle_id"],
        }
        for position, row in enumerate(rows, start=1)
    ]


def get_active_vehicle(connection, policy_id: int, vehicle_id: int):
    return connection.execute(
        "SELECT * FROM vehicles"
        " WHERE policy_id = ? AND vehicle_id = ? AND active = 1",
        (policy_id, vehicle_id),
    ).fetchone()
