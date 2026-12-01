"""Diagnose fixed semantic ground-truth cardinalities without writing artifacts.

This utility executes only the five registered diagnostic SELECT statements
below. It uses the existing SSA SQL configuration and identity safeguards and
emits a single JSON result on success. It does not accept arbitrary SQL,
capture customer detail, or invoke the assistant, Ollama, or ChromaDB.
"""

from datetime import datetime, timezone
import argparse
import json
import os
from pathlib import Path
import sys
from typing import Any, Callable, Sequence

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ssa.config_validation import SQLConfiguration, validate_sql_configuration
from ssa.db import get_connection
from ssa.sql_validator import validate_sql
from scripts.capture_semantic_ground_truth import (
    EXPECTED_DATABASE,
    EXPECTED_LOGIN,
    _validate_identity,
)


DIAGNOSTIC_SCHEMA_VERSION = 1
REFERENCE_CAPTURE_LIMIT = 1000
ASSISTANT_EXECUTION_LIMIT = 100

DIAGNOSTICS: tuple[dict[str, Any], ...] = (
    {
        "name": "customer_count",
        "sql": """SELECT COUNT_BIG(*) AS CustomerCount
FROM Sales.Customer;""",
        "columns": ["CustomerCount"],
        "fields": ["customer_count"],
    },
    {
        "name": "customers_with_orders",
        "sql": """SELECT COUNT_BIG(DISTINCT soh.CustomerID) AS CustomersWithOrders
FROM Sales.SalesOrderHeader AS soh;""",
        "columns": ["CustomersWithOrders"],
        "fields": ["customers_with_orders"],
    },
    {
        "name": "customers_with_zero_orders",
        "sql": """SELECT COUNT_BIG(*) AS CustomersWithZeroOrders
FROM Sales.Customer AS c
LEFT JOIN Sales.SalesOrderHeader AS soh
    ON soh.CustomerID = c.CustomerID
WHERE soh.SalesOrderID IS NULL;""",
        "columns": ["CustomersWithZeroOrders"],
        "fields": ["customers_with_zero_orders"],
    },
    {
        "name": "sales_order_counts",
        "sql": """SELECT
    COUNT_BIG(*) AS SalesOrderCount,
    COUNT_BIG(DISTINCT soh.SalesOrderID) AS DistinctSalesOrderIDs
FROM Sales.SalesOrderHeader AS soh;""",
        "columns": ["SalesOrderCount", "DistinctSalesOrderIDs"],
        "fields": ["sales_order_count", "distinct_sales_order_ids"],
    },
    {
        "name": "orphan_order_customers",
        "sql": """SELECT COUNT_BIG(*) AS OrphanOrderCustomers
FROM Sales.SalesOrderHeader AS soh
LEFT JOIN Sales.Customer AS c
    ON c.CustomerID = soh.CustomerID
WHERE c.CustomerID IS NULL;""",
        "columns": ["OrphanOrderCustomers"],
        "fields": ["orphan_order_customers"],
    },
)


class CardinalityDiagnosticError(RuntimeError):
    """Raised when fixed cardinality diagnostics cannot complete safely."""


class CardinalityConsistencyError(CardinalityDiagnosticError):
    """Raised when completed diagnostics contradict one another."""

    def __init__(self, report: dict[str, Any]) -> None:
        super().__init__("Cardinality consistency checks failed.")
        self.report = report


def _validate_configuration(configuration: SQLConfiguration) -> None:
    if configuration.database != EXPECTED_DATABASE:
        raise CardinalityDiagnosticError(
            "SQL_DATABASE must be AdventureWorks2025 for this diagnostic."
        )
    if configuration.trusted_connection:
        raise CardinalityDiagnosticError(
            "The diagnostic requires SQL authentication with SSA_ReadOnly."
        )
    if os.getenv("SQL_USERNAME", "").strip() != EXPECTED_LOGIN:
        raise CardinalityDiagnosticError(
            "SQL_USERNAME must be SSA_ReadOnly for this diagnostic."
        )


def _count_values(cursor: Any, diagnostic: dict[str, Any]) -> list[int]:
    validated_sql = validate_sql(diagnostic["sql"])
    cursor.execute(validated_sql)
    columns = [column[0] for column in cursor.description]
    if columns != diagnostic["columns"]:
        raise CardinalityDiagnosticError(
            f"{diagnostic['name']} returned unexpected columns."
        )
    rows = cursor.fetchmany(2)
    if len(rows) == 0:
        raise CardinalityDiagnosticError(
            f"{diagnostic['name']} returned no result row."
        )
    if len(rows) > 1:
        raise CardinalityDiagnosticError(
            f"{diagnostic['name']} returned more than one result row."
        )
    row = rows[0]
    try:
        row_length = len(row)
        if row_length != len(diagnostic["fields"]):
            raise CardinalityDiagnosticError(
                f"{diagnostic['name']} returned a malformed result row."
            )
        values_from_row = [row[index] for index in range(row_length)]
    except CardinalityDiagnosticError:
        raise
    except (IndexError, KeyError, TypeError) as exc:
        raise CardinalityDiagnosticError(
            f"{diagnostic['name']} returned a malformed result row."
        ) from exc
    if len(values_from_row) != len(diagnostic["fields"]):
        raise CardinalityDiagnosticError(
            f"{diagnostic['name']} returned a malformed result row."
        )
    values: list[int] = []
    for value in values_from_row:
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise CardinalityDiagnosticError(
                f"{diagnostic['name']} returned an invalid count value."
            )
        values.append(value)
    return values


def _build_report(
    identity: dict[str, str],
    counts: dict[str, int],
    diagnosed_at: datetime,
) -> dict[str, Any]:
    checks = {
        "sales_order_count_equals_distinct_sales_order_ids": (
            counts["sales_order_count"] == counts["distinct_sales_order_ids"]
        ),
        "orphan_order_customers_equals_zero": counts["orphan_order_customers"] == 0,
        "customer_partition_matches": (
            counts["customers_with_orders"] + counts["customers_with_zero_orders"]
            == counts["customer_count"]
            if counts["orphan_order_customers"] == 0
            else False
        ),
        "customers_with_orders_do_not_exceed_sales_orders": (
            counts["customers_with_orders"] <= counts["sales_order_count"]
        ),
    }
    failed_checks = [name for name, passed in checks.items() if not passed]
    expected = {
        "AW2025-002": counts["customers_with_orders"],
        "AW2025-003": counts["customers_with_orders"],
        "AW2025-005": counts["customer_count"],
    }
    expected_limits = {
        case_id: {
            "row_count": row_count,
            "exceeds_reference_capture_limit": row_count > REFERENCE_CAPTURE_LIMIT,
            "exceeds_assistant_execution_limit": row_count > ASSISTANT_EXECUTION_LIMIT,
        }
        for case_id, row_count in expected.items()
    }
    report = {
        "diagnostic_schema_version": DIAGNOSTIC_SCHEMA_VERSION,
        "diagnosed_at_utc": diagnosed_at.astimezone(timezone.utc).isoformat(),
        "database_name": identity["database_name"],
        "sql_server_version": identity["sql_server_version"],
        **counts,
        "expected_reference_cardinalities": expected,
        "expected_cardinality_limits": expected_limits,
        "consistency_checks": checks,
        "failed_checks": failed_checks,
    }
    return report


def diagnose_cardinality_on_cursor(
    cursor: Any,
    configuration: SQLConfiguration,
    *,
    diagnosed_at: datetime | None = None,
) -> dict[str, Any]:
    """Run fixed diagnostics on a caller-owned connection cursor."""

    _validate_configuration(configuration)
    identity = _validate_identity(cursor, configuration)
    counts: dict[str, int] = {}
    for diagnostic in DIAGNOSTICS:
        values = _count_values(cursor, diagnostic)
        counts.update(dict(zip(diagnostic["fields"], values)))
    report = _build_report(
        identity,
        counts,
        diagnosed_at or datetime.now(timezone.utc),
    )
    if report["failed_checks"]:
        raise CardinalityConsistencyError(report)
    return report


def diagnose_cardinality(
    *,
    connection_factory: Callable[[], Any] = get_connection,
    configuration_validator: Callable[[], SQLConfiguration] = validate_sql_configuration,
    diagnosed_at: datetime | None = None,
) -> dict[str, Any]:
    """Execute all fixed diagnostics and return one validated JSON-compatible report."""

    configuration = configuration_validator()
    _validate_configuration(configuration)
    connection = None
    cursor = None
    primary_error: Exception | None = None
    report: dict[str, Any] | None = None
    try:
        connection = connection_factory()
        cursor = connection.cursor()
        report = diagnose_cardinality_on_cursor(
            cursor, configuration, diagnosed_at=diagnosed_at
        )
    except CardinalityDiagnosticError as exc:
        primary_error = exc
    except Exception as exc:
        primary_error = CardinalityDiagnosticError(
            "Cardinality diagnostic execution failed."
        )
        primary_error.__cause__ = exc
    finally:
        cleanup_error: Exception | None = None
        try:
            if cursor is not None:
                cursor.close()
        except Exception as exc:
            cleanup_error = exc
        try:
            if connection is not None:
                try:
                    connection.rollback()
                finally:
                    connection.close()
        except Exception as exc:
            cleanup_error = cleanup_error or exc
        if primary_error is None and cleanup_error is not None:
            primary_error = CardinalityDiagnosticError(
                "Cardinality diagnostic cleanup failed."
            )
            primary_error.__cause__ = cleanup_error
    if primary_error is not None:
        raise primary_error
    assert report is not None
    return report


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args(argv)
    try:
        report = diagnose_cardinality()
    except CardinalityConsistencyError as exc:
        print(json.dumps(exc.report, ensure_ascii=False, separators=(",", ":")))
        return 1
    except Exception as exc:
        print(
            f"Cardinality diagnostic failed: {type(exc).__name__}.",
            file=sys.stderr,
        )
        return 1
    print(json.dumps(report, ensure_ascii=False, separators=(",", ":")))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
