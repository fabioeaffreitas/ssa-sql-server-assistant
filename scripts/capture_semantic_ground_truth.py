"""Capture reviewed semantic-evaluation reference results from SQL Server.

This utility executes explicitly registered, approved, single-statement SELECT
reference queries and writes review artifacts. Omitting ``--case-id`` selects
the original two-case pilot; repeating ``--case-id`` permits an explicitly
selected batch. It never calls the assistant, Ollama, or ChromaDB.
"""

from datetime import date, datetime, timezone
from decimal import Decimal
import json
import os
from pathlib import Path
import sys
from typing import Any, Callable, Sequence

# When run by file path, Python puts ``scripts`` on sys.path instead of the
# repository root. Keep module execution unchanged while making the documented
# direct command resolve the local package without installation or PYTHONPATH.
if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ssa.config_validation import SQLConfiguration, validate_sql_configuration
from ssa.db import get_connection
from ssa.sql_validator import validate_sql


EXPECTED_DATABASE = "AdventureWorks2025"
EXPECTED_LOGIN = "SSA_ReadOnly"
SAFETY_ROW_LIMIT = 1000
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "reports" / "semantic_ground_truth"
IDENTITY_SQL = (
    "SELECT DB_NAME() AS DatabaseName, "
    "SUSER_SNAME() AS LoginName, "
    "CAST(SERVERPROPERTY('ProductVersion') AS nvarchar(128)) AS SQLServerVersion"
)

REFERENCE_CASES = (
    {
        "case_id": "AW2025-004",
        "question": "Show the 10 most expensive products by list price.",
        "sql": """SELECT TOP (10)
    p.ProductID,
    p.Name,
    p.ListPrice
FROM Production.Product AS p
ORDER BY
    p.ListPrice DESC,
    p.ProductID ASC;""",
        "ordering_policy": "ListPrice descending, ProductID ascending tie-breaker.",
        "top_n": 10,
    },
    {
        "case_id": "AW2025-012",
        "question": "Show customers with more than 10 sales orders.",
        "sql": """SELECT
    c.CustomerID,
    COUNT(soh.SalesOrderID) AS SalesOrderCount
FROM Sales.Customer AS c
INNER JOIN Sales.SalesOrderHeader AS soh
    ON soh.CustomerID = c.CustomerID
GROUP BY
    c.CustomerID
HAVING COUNT(soh.SalesOrderID) > 10
ORDER BY
    COUNT(soh.SalesOrderID) DESC,
    c.CustomerID ASC;""",
        "ordering_policy": "SalesOrderCount descending, CustomerID ascending tie-breaker; semantic comparison may be order-insensitive.",
        "top_n": None,
    },
    {
        "case_id": "AW2025-007",
        "question": "Show total sales by sales territory.",
        "sql": """SELECT
    st.TerritoryID,
    CASE
        WHEN st.TerritoryID IS NULL THEN N'[Unassigned]'
        ELSE st.Name
    END AS TerritoryName,
    SUM(COALESCE(soh.TotalDue, CONVERT(money, 0))) AS TotalSales
FROM Sales.SalesTerritory AS st
FULL OUTER JOIN Sales.SalesOrderHeader AS soh
    ON soh.TerritoryID = st.TerritoryID
GROUP BY
    st.TerritoryID,
    st.Name
ORDER BY
    CASE WHEN st.TerritoryID IS NULL THEN 1 ELSE 0 END,
    st.TerritoryID ASC;""",
        "ordering_policy": "Deterministic territory ordering; semantic comparison is order-insensitive.",
        "top_n": None,
        "expected_columns": ["TerritoryID", "TerritoryName", "TotalSales"],
        "required_sql_invariants": [
            "table:Sales.SalesOrderHeader",
            "table:Sales.SalesTerritory",
            "aggregate:SUM",
        ],
        "forbidden_sql_invariants": [],
        "order_sensitive": False,
        "numeric_tolerance": None,
        "business_definition": (
            "TotalDue includes tax and freight; all order statuses are included; "
            "territories without orders have zero sales; NULL or unmatched territory "
            "attribution is preserved as [Unassigned] without an invented ID."
        ),
    },
    {
        "case_id": "AW2025-008",
        "question": "Show the number of sales orders per year.",
        "sql": """SELECT
    DATEPART(YEAR, soh.OrderDate) AS OrderYear,
    COUNT(soh.SalesOrderID) AS SalesOrderCount
FROM Sales.SalesOrderHeader AS soh
GROUP BY DATEPART(YEAR, soh.OrderDate)
ORDER BY OrderYear ASC;""",
        "ordering_policy": "Calendar years ascending; semantic comparison is order-insensitive.",
        "top_n": None,
        "expected_columns": ["OrderYear", "SalesOrderCount"],
        "required_sql_invariants": [
            "table:Sales.SalesOrderHeader",
            "aggregate:COUNT",
        ],
        "forbidden_sql_invariants": [],
        "order_sensitive": False,
        "numeric_tolerance": None,
        "business_definition": (
            "Calendar year is derived from OrderDate; SalesOrderID is counted; "
            "all represented years and all order statuses are included."
        ),
    },
    {
        "case_id": "AW2025-010",
        "question": "Show total sales for orders placed in 2024.",
        "sql": """SELECT
    SUM(soh.TotalDue) AS TotalSales
FROM Sales.SalesOrderHeader AS soh
WHERE soh.OrderDate >= CONVERT(datetime, '20240101', 112)
  AND soh.OrderDate < CONVERT(datetime, '20250101', 112);""",
        "ordering_policy": "Single aggregate row; no ordering applies.",
        "top_n": None,
        "expected_columns": ["TotalSales"],
        "expected_row_count": 1,
        "required_sql_invariants": [
            "table:Sales.SalesOrderHeader",
            "aggregate:SUM",
        ],
        "forbidden_sql_invariants": [],
        "order_sensitive": False,
        "numeric_tolerance": None,
        "business_definition": (
            "TotalDue includes tax and freight; OrderDate uses the half-open 2024 "
            "calendar interval; all order statuses are included; no-match results "
            "preserve NULL."
        ),
    },
    {
        "case_id": "AW2025-001",
        "question": "Show the top 10 customers by total sales.",
        "sql": """SELECT TOP (10)
    soh.CustomerID,
    SUM(soh.TotalDue) AS TotalSales
FROM Sales.SalesOrderHeader AS soh
GROUP BY
    soh.CustomerID
ORDER BY
    TotalSales DESC,
    soh.CustomerID ASC;""",
        "ordering_policy": "Deterministic ranked reference result; semantic comparison is order-sensitive.",
        "top_n": 10,
        "expected_columns": ["CustomerID", "TotalSales"],
        "expected_row_count": 10,
        "required_sql_invariants": [
            "table:Sales.SalesOrderHeader", "aggregate:SUM", "top:10"
        ],
        "forbidden_sql_invariants": [],
        "order_sensitive": True,
        "numeric_tolerance": None,
        "business_definition": (
            "Total sales means TotalDue, including tax and freight. Include all "
            "order statuses and customers represented by recorded orders. Customer "
            "identity is CustomerID; customer names are not required. Rank by total "
            "sales descending, with CustomerID ascending as the deterministic tie-breaker."
        ),
    },
    {
        "case_id": "AW2025-009",
        "question": "Show the top 10 products by total quantity sold.",
        "sql": """SELECT TOP (10)
    p.ProductID,
    p.Name,
    SUM(CONVERT(bigint, sod.OrderQty)) AS TotalQuantity
FROM Sales.SalesOrderDetail AS sod
INNER JOIN Production.Product AS p
    ON p.ProductID = sod.ProductID
GROUP BY
    p.ProductID,
    p.Name
ORDER BY
    TotalQuantity DESC,
    p.ProductID ASC;""",
        "ordering_policy": "Deterministic ranked reference result; semantic comparison is order-sensitive.",
        "top_n": 10,
        "expected_columns": ["ProductID", "Name", "TotalQuantity"],
        "expected_row_count": 10,
        "required_sql_invariants": [
            "table:Sales.SalesOrderDetail", "table:Production.Product",
            "aggregate:SUM", "top:10"
        ],
        "forbidden_sql_invariants": [],
        "order_sensitive": True,
        "numeric_tolerance": None,
        "business_definition": (
            "Product identity is ProductID. Include product name. Total quantity is "
            "the sum of recorded OrderQty values across all order-detail rows, "
            "regardless of order status. Convert OrderQty to bigint before aggregation "
            "to avoid the ordinary int aggregation limit. Rank by total quantity "
            "descending, with ProductID ascending as the deterministic tie-breaker."
        ),
    },
    {
        "case_id": "AW2025-011",
        "question": "Show the top 5 products by total sales.",
        "sql": """SELECT TOP (5)
    p.ProductID,
    p.Name,
    SUM(sod.LineTotal) AS TotalSales
FROM Sales.SalesOrderDetail AS sod
INNER JOIN Production.Product AS p
    ON p.ProductID = sod.ProductID
GROUP BY
    p.ProductID,
    p.Name
ORDER BY
    TotalSales DESC,
    p.ProductID ASC;""",
        "ordering_policy": "Deterministic ranked reference result; semantic comparison is order-sensitive.",
        "top_n": 5,
        "expected_columns": ["ProductID", "Name", "TotalSales"],
        "expected_row_count": 5,
        "required_sql_invariants": [
            "table:Sales.SalesOrderDetail", "table:Production.Product",
            "aggregate:SUM", "top:5"
        ],
        "forbidden_sql_invariants": [],
        "order_sensitive": True,
        "numeric_tolerance": None,
        "business_definition": (
            "Product-level sales means the sum of Sales.SalesOrderDetail.LineTotal, "
            "representing recorded line amounts after applicable line discounts. Do "
            "not allocate header-level tax or freight to products. Include all "
            "recorded order-detail rows regardless of order status. Rank by total sales "
            "descending, with ProductID ascending as the deterministic tie-breaker. "
            "The metadata describes the LineTotal expression but does not independently "
            "establish its executable computed-column definition."
        ),
    },
    {
        "case_id": "AW2025-014",
        "question": "Show total sales by month.",
        "sql": """SELECT
    DATEPART(YEAR, soh.OrderDate) AS OrderYear,
    DATEPART(MONTH, soh.OrderDate) AS OrderMonth,
    SUM(soh.TotalDue) AS TotalSales
FROM Sales.SalesOrderHeader AS soh
GROUP BY
    DATEPART(YEAR, soh.OrderDate),
    DATEPART(MONTH, soh.OrderDate)
ORDER BY
    OrderYear ASC,
    OrderMonth ASC;""",
        "ordering_policy": "Deterministic chronological reference result; semantic comparison is order-sensitive.",
        "top_n": None,
        "expected_columns": ["OrderYear", "OrderMonth", "TotalSales"],
        "required_sql_invariants": ["table:Sales.SalesOrderHeader", "aggregate:SUM"],
        "forbidden_sql_invariants": [],
        "order_sensitive": True,
        "numeric_tolerance": None,
        "business_definition": (
            "Group by distinct calendar year and month derived from OrderDate. Total "
            "sales means TotalDue, including tax and freight. Include all order statuses "
            "and represented calendar months only; do not fabricate missing months or "
            "combine the same month across different years. Order chronologically by year "
            "and month."
        ),
    },
    {
        "case_id": "AW2025-006",
        "question": "Show the top 5 customers by total sales, including their names.",
        "sql": """SELECT TOP (5)
    c.CustomerID,
    CASE
        WHEN c.StoreID IS NOT NULL THEN s.Name
        WHEN p.BusinessEntityID IS NOT NULL THEN
            CONCAT(p.FirstName, N' ', p.LastName)
        ELSE NULL
    END AS CustomerName,
    SUM(soh.TotalDue) AS TotalSales
FROM Sales.Customer AS c
INNER JOIN Sales.SalesOrderHeader AS soh
    ON soh.CustomerID = c.CustomerID
LEFT JOIN Sales.Store AS s
    ON s.BusinessEntityID = c.StoreID
LEFT JOIN Person.Person AS p
    ON p.BusinessEntityID = c.PersonID
GROUP BY
    c.CustomerID,
    c.StoreID,
    s.Name,
    p.BusinessEntityID,
    p.FirstName,
    p.LastName
ORDER BY
    TotalSales DESC,
    c.CustomerID ASC;""",
        "ordering_policy": "Deterministic ranked reference result; semantic comparison is order-sensitive.",
        "top_n": 5,
        "expected_columns": ["CustomerID", "CustomerName", "TotalSales"],
        "expected_row_count": 5,
        "required_sql_invariants": [
            "table:Sales.Customer", "table:Sales.SalesOrderHeader",
            "table:Sales.Store", "table:Person.Person", "aggregate:SUM", "top:5"
        ],
        "forbidden_sql_invariants": [],
        "order_sensitive": True,
        "numeric_tolerance": None,
        "business_definition": (
            "CustomerID identifies the customer. Total sales means SUM(TotalDue), "
            "including tax and freight. Include all order statuses and customers "
            "represented by recorded orders. StoreID takes precedence over PersonID; "
            "store customers use Store.Name and individual customers use FirstName "
            "plus a single space plus LastName. Omit middle names, titles and suffixes. "
            "Return NULL for unresolved names without falling back from an unresolved "
            "StoreID. Duplicate display names are allowed. Rank by TotalSales descending "
            "and CustomerID ascending."
        ),
    },
    {
        "case_id": "AW2025-013",
        "question": "Show products that have no product subcategory.",
        "sql": """SELECT
    p.ProductID,
    p.Name
FROM Production.Product AS p
WHERE p.ProductSubcategoryID IS NULL
ORDER BY
    p.ProductID ASC;""",
        "ordering_policy": "ProductID ascending reference presentation; semantic comparison is order-insensitive.",
        "top_n": None,
        "expected_columns": ["ProductID", "Name"],
        "expected_row_count": None,
        "required_sql_invariants": ["table:Production.Product"],
        "forbidden_sql_invariants": [],
        "order_sensitive": False,
        "numeric_tolerance": None,
        "business_definition": (
            "Include products where ProductSubcategoryID IS NULL. Exclude non-null "
            "orphan references. Include discontinued and zero-priced products. Return "
            "ProductID and Name. The reference output is ordered by ProductID ascending, "
            "but semantic comparison is order-insensitive."
        ),
    },
    {
        "case_id": "AW2025-002",
        "question": "Show total sales before tax and freight by customer.",
        "sql": """SELECT soh.CustomerID, SUM(soh.SubTotal) AS TotalSales
FROM Sales.SalesOrderHeader AS soh
GROUP BY soh.CustomerID
ORDER BY soh.CustomerID ASC;""",
        "ordering_policy": "CustomerID ascending reference presentation; semantic comparison is order-insensitive.",
        "top_n": None,
        "expected_columns": ["CustomerID", "TotalSales"],
        "expected_row_count": None,
        "required_sql_invariants": ["table:Sales.SalesOrderHeader", "aggregate:SUM"],
        "forbidden_sql_invariants": [],
        "order_sensitive": False,
        "numeric_tolerance": None,
        "business_definition": (
            "Total sales means SUM(SubTotal), excluding tax and freight. Include all "
            "order statuses and represented customers only. CustomerID is the customer identity."
        ),
    },
    {
        "case_id": "AW2025-003",
        "question": "Show total sales including tax and freight by customer.",
        "sql": """SELECT soh.CustomerID, SUM(soh.TotalDue) AS TotalSales
FROM Sales.SalesOrderHeader AS soh
GROUP BY soh.CustomerID
ORDER BY soh.CustomerID ASC;""",
        "ordering_policy": "CustomerID ascending reference presentation; semantic comparison is order-insensitive.",
        "top_n": None,
        "expected_columns": ["CustomerID", "TotalSales"],
        "expected_row_count": None,
        "required_sql_invariants": ["table:Sales.SalesOrderHeader", "aggregate:SUM"],
        "forbidden_sql_invariants": [],
        "order_sensitive": False,
        "numeric_tolerance": None,
        "business_definition": (
            "Total sales means SUM(TotalDue), including tax and freight. Include all "
            "order statuses and represented customers only. CustomerID is the customer identity."
        ),
    },
    {
        "case_id": "AW2025-005",
        "question": "Show the number of sales orders per customer.",
        "sql": """SELECT c.CustomerID, COUNT(soh.SalesOrderID) AS SalesOrderCount
FROM Sales.Customer AS c
LEFT JOIN Sales.SalesOrderHeader AS soh
    ON soh.CustomerID = c.CustomerID
GROUP BY c.CustomerID
ORDER BY c.CustomerID ASC;""",
        "ordering_policy": "CustomerID ascending reference presentation; semantic comparison is order-insensitive.",
        "top_n": None,
        "expected_columns": ["CustomerID", "SalesOrderCount"],
        "expected_row_count": None,
        "required_sql_invariants": [
            "table:Sales.Customer", "table:Sales.SalesOrderHeader", "aggregate:COUNT"
        ],
        "forbidden_sql_invariants": [],
        "order_sensitive": False,
        "numeric_tolerance": None,
        "business_definition": (
            "Include all customers, including customers with zero orders, and all order "
            "statuses. CustomerID is the customer identity."
        ),
    },
)

REFERENCE_CASES_BY_ID = {case["case_id"]: case for case in REFERENCE_CASES}
PILOT_CASE_IDS = ("AW2025-004", "AW2025-012")
LARGE_CARDINALITY_CASE_IDS = ("AW2025-002", "AW2025-003", "AW2025-005")
LARGE_CARDINALITY_LIMIT = 20_000


def select_reference_cases(case_ids: Sequence[str] | None = None) -> tuple[dict[str, Any], ...]:
    """Select registered cases; omitted selection preserves the two-case pilot."""

    selected_ids = list(PILOT_CASE_IDS if case_ids is None else case_ids)
    if not selected_ids:
        raise GroundTruthCaptureError("At least one reference case must be selected.")
    if len(set(selected_ids)) != len(selected_ids):
        raise GroundTruthCaptureError("Duplicate reference case IDs are not allowed.")
    unknown = [case_id for case_id in selected_ids if case_id not in REFERENCE_CASES_BY_ID]
    if unknown:
        raise GroundTruthCaptureError(f"Unknown reference case ID: {unknown[0]}.")
    return tuple(REFERENCE_CASES_BY_ID[case_id] for case_id in selected_ids)


class GroundTruthCaptureError(RuntimeError):
    """Raised when safe, complete ground-truth capture cannot finish."""


def _json_value(value: Any) -> Any:
    """Convert supported SQL values without losing numeric/date precision."""

    if value is None or isinstance(value, (str, int, bool, float)):
        return value
    if isinstance(value, Decimal):
        return {"__type__": "decimal", "value": format(value, "f")}
    if isinstance(value, datetime):
        return {"__type__": "datetime", "value": value.isoformat()}
    if isinstance(value, date):
        return {"__type__": "date", "value": value.isoformat()}
    raise GroundTruthCaptureError(
        f"Unsupported result value type: {type(value).__name__}."
    )


def _row_mapping(cursor: Any, row: Any) -> dict[str, Any]:
    columns = [column[0] for column in cursor.description]
    return {column: _json_value(value) for column, value in zip(columns, row)}


def _validate_large_rows(
    case_id: str,
    rows: Sequence[Any],
    expected_row_count: int,
) -> dict[str, Any]:
    """Validate large-case shape and return set-based reconciliation evidence."""

    if len(rows) != expected_row_count:
        raise GroundTruthCaptureError(
            f"{case_id} returned {len(rows)} rows; expected exactly "
            f"{expected_row_count}."
        )
    customer_ids: set[int] = set()
    zero_order_ids: set[int] = set()
    total_order_count = 0
    for row in rows:
        try:
            if len(row) != 2:
                raise GroundTruthCaptureError(f"{case_id} returned a malformed row.")
            customer_id, value = row[0], row[1]
        except GroundTruthCaptureError:
            raise
        except (AttributeError, IndexError, KeyError, TypeError) as exc:
            raise GroundTruthCaptureError(f"{case_id} returned a malformed row.") from exc
        if isinstance(customer_id, bool) or not isinstance(customer_id, int):
            raise GroundTruthCaptureError(f"{case_id} returned an invalid CustomerID.")
        if customer_id in customer_ids:
            raise GroundTruthCaptureError(f"{case_id} returned duplicate CustomerID values.")
        customer_ids.add(customer_id)
        if case_id in {"AW2025-002", "AW2025-003"}:
            if not isinstance(value, Decimal) or not value.is_finite() or value.as_tuple().exponent != -4:
                raise GroundTruthCaptureError(
                    f"{case_id} returned a NULL or invalid four-decimal monetary value."
                )
        else:
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise GroundTruthCaptureError(
                    "AW2025-005 returned a NULL, invalid, or negative order count."
                )
            total_order_count += value
            if value == 0:
                zero_order_ids.add(customer_id)
    return {
        "customer_ids": customer_ids,
        "zero_order_ids": zero_order_ids,
        "total_order_count": total_order_count,
    }


def _capture_query(
    cursor: Any,
    case: dict[str, Any],
    *,
    expected_row_count: int | None = None,
) -> dict[str, Any]:
    """Execute one approved query and fail instead of silently truncating."""

    sql = validate_sql(case["sql"])
    cursor.execute(sql)
    effective_limit = (
        LARGE_CARDINALITY_LIMIT
        if case["case_id"] in LARGE_CARDINALITY_CASE_IDS
        else SAFETY_ROW_LIMIT
    )
    rows = cursor.fetchmany(effective_limit + 1)
    if len(rows) > effective_limit:
        raise GroundTruthCaptureError(
            f"{case['case_id']} exceeded the capture safety limit of "
            f"{effective_limit:,} rows."
        )

    columns = [column[0] for column in cursor.description]
    expected_columns = case.get("expected_columns")
    if expected_columns is not None and columns != expected_columns:
        raise GroundTruthCaptureError(
            f"{case['case_id']} returned unexpected columns."
        )
    if expected_row_count is None:
        expected_row_count = case.get("expected_row_count")
    if expected_row_count is not None and len(rows) != expected_row_count:
        if case["case_id"] == "AW2025-010":
            raise GroundTruthCaptureError(
                "AW2025-010 must return exactly one aggregate row."
            )
        raise GroundTruthCaptureError(
            f"{case['case_id']} returned {len(rows)} rows; expected "
            f"exactly {expected_row_count}."
        )
    observations = None
    if case["case_id"] in LARGE_CARDINALITY_CASE_IDS:
        if expected_row_count is None:
            raise GroundTruthCaptureError("Large-cardinality expected row count is missing.")
        observations = _validate_large_rows(case["case_id"], rows, expected_row_count)
    serialized_rows = [
        [_json_value(value) for value in row]
        for row in rows
    ]
    top_n = case["top_n"]
    result = {
        "columns": columns,
        "rows": serialized_rows,
        "row_count": len(serialized_rows),
        "truncated": False,
        "top_n_complete": None if top_n is None else len(serialized_rows) >= top_n,
    }
    if observations is not None:
        result["_large_observations"] = observations
        result["effective_capture_limit"] = effective_limit
        result["complete"] = True
    return result


def _validate_identity(cursor: Any, configuration: SQLConfiguration) -> dict[str, str]:
    """Verify the connected database and login without exposing the login."""

    cursor.execute(validate_sql(IDENTITY_SQL))
    row = cursor.fetchone()
    if row is None:
        raise GroundTruthCaptureError("SQL Server identity check returned no row.")

    identity = _row_mapping(cursor, row)
    database = identity.get("DatabaseName")
    login = identity.get("LoginName")
    version = identity.get("SQLServerVersion")
    if database != EXPECTED_DATABASE:
        raise GroundTruthCaptureError(
            "Connected database is not the required AdventureWorks2025 database."
        )
    if configuration.trusted_connection or login != EXPECTED_LOGIN:
        raise GroundTruthCaptureError(
            "Connected login is not the required read-only SQL authentication account."
        )
    return {
        "database_name": database,
        "sql_server_version": version,
    }


def _reconcile_large_cases(
    observations: dict[str, dict[str, Any]],
    diagnostic_report: dict[str, Any],
    selected_ids: set[str],
) -> None:
    """Apply cross-case and diagnostic cardinality checks with set operations."""

    expected = diagnostic_report["expected_reference_cardinalities"]
    for case_id in selected_ids & set(LARGE_CARDINALITY_CASE_IDS):
        if observations[case_id]["row_count"] != expected[case_id]:
            raise GroundTruthCaptureError(
                f"{case_id} row count does not agree with fresh diagnostics."
            )
    if {"AW2025-002", "AW2025-003"}.issubset(selected_ids):
        if observations["AW2025-002"]["customer_ids"] != observations["AW2025-003"]["customer_ids"]:
            raise GroundTruthCaptureError("AW2025-002 and AW2025-003 CustomerID sets differ.")
    if "AW2025-005" in selected_ids:
        five = observations["AW2025-005"]
        if len(five["zero_order_ids"]) != diagnostic_report["customers_with_zero_orders"]:
            raise GroundTruthCaptureError("AW2025-005 zero-order population disagrees with diagnostics.")
        if five["total_order_count"] != diagnostic_report["sales_order_count"]:
            raise GroundTruthCaptureError("AW2025-005 order-count total disagrees with diagnostics.")
        positive_ids = five["customer_ids"] - five["zero_order_ids"]
        for case_id in ("AW2025-002", "AW2025-003"):
            if case_id in selected_ids and observations[case_id]["customer_ids"] != positive_ids:
                raise GroundTruthCaptureError(
                    f"{case_id} CustomerID set does not match AW2025-005 positive-order customers."
                )


def capture_ground_truth(
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    *,
    connection_factory: Callable[[], Any] = get_connection,
    configuration_validator: Callable[[], SQLConfiguration] = validate_sql_configuration,
    captured_at: datetime | None = None,
    diagnosed_at: datetime | None = None,
    case_ids: Sequence[str] | None = None,
) -> Path:
    """Capture both reference results and return the written artifact path."""

    configuration = configuration_validator()
    if configuration.database != EXPECTED_DATABASE:
        raise GroundTruthCaptureError(
            "SQL_DATABASE must be AdventureWorks2025 for this capture."
        )
    if configuration.trusted_connection:
        raise GroundTruthCaptureError(
            "Ground-truth capture requires SQL authentication with SSA_ReadOnly."
        )
    if os.getenv("SQL_USERNAME", "").strip() != EXPECTED_LOGIN:
        raise GroundTruthCaptureError(
            "SQL_USERNAME must be SSA_ReadOnly for this capture."
        )

    selected_cases = select_reference_cases(case_ids)
    connection = None
    cursor = None
    try:
        connection = connection_factory()
        cursor = connection.cursor()
        large_selected = bool(set(case["case_id"] for case in selected_cases) & set(LARGE_CARDINALITY_CASE_IDS))
        captured_timestamp = captured_at
        if large_selected and captured_timestamp is not None and (
            captured_timestamp.tzinfo is None
            or captured_timestamp.utcoffset() is None
            or captured_timestamp.utcoffset().total_seconds() != 0
        ):
            raise GroundTruthCaptureError(
                "Large-cardinality capture timestamp must be timezone-aware UTC."
            )
        diagnostic_report = None
        if large_selected:
            if diagnosed_at is not None and (
                diagnosed_at.tzinfo is None
                or diagnosed_at.utcoffset() is None
                or diagnosed_at.utcoffset().total_seconds() != 0
            ):
                raise GroundTruthCaptureError(
                    "Diagnostic timestamp must be timezone-aware UTC."
                )
            from scripts.diagnose_semantic_ground_truth_cardinality import (
                diagnose_cardinality_on_cursor,
            )

            try:
                diagnostic_report = diagnose_cardinality_on_cursor(
                    cursor, configuration, diagnosed_at=diagnosed_at
                )
            except Exception as exc:
                raise GroundTruthCaptureError(
                    "Fresh cardinality diagnostics failed."
                ) from exc
            for case_id in set(case["case_id"] for case in selected_cases) & set(LARGE_CARDINALITY_CASE_IDS):
                expected = diagnostic_report["expected_reference_cardinalities"][case_id]
                if expected > LARGE_CARDINALITY_LIMIT:
                    raise GroundTruthCaptureError(
                        f"{case_id} expected cardinality exceeds the {LARGE_CARDINALITY_LIMIT:,}-row ceiling."
                    )
            identity = {
                "database_name": diagnostic_report["database_name"],
                "sql_server_version": diagnostic_report["sql_server_version"],
            }
        else:
            identity = _validate_identity(cursor, configuration)
        if captured_timestamp is None:
            captured_timestamp = datetime.now(timezone.utc)
        if diagnostic_report is not None and (
            datetime.fromisoformat(diagnostic_report["diagnosed_at_utc"]) > captured_timestamp
        ):
            raise GroundTruthCaptureError(
                "Diagnostic timestamp must not be after capture timestamp."
            )
        cases = []
        observations: dict[str, dict[str, Any]] = {}
        for case in selected_cases:
            case_id = case["case_id"]
            expected_row_count = (
                diagnostic_report["expected_reference_cardinalities"][case_id]
                if diagnostic_report is not None and case_id in LARGE_CARDINALITY_CASE_IDS
                else None
            )
            captured_result = _capture_query(
                cursor, case, expected_row_count=expected_row_count
            )
            if case_id in LARGE_CARDINALITY_CASE_IDS:
                large_observation = captured_result.pop("_large_observations")
                large_observation["row_count"] = captured_result["row_count"]
                observations[case_id] = large_observation
                captured_result["expected_row_count"] = expected_row_count
            cases.append({
                "case_id": case_id,
                "question": case["question"],
                "reference_sql": case["sql"],
                "ordering_policy": case["ordering_policy"],
                "captured_result": captured_result,
            })
        if diagnostic_report is not None:
            _reconcile_large_cases(observations, diagnostic_report, set(
                case["case_id"] for case in selected_cases
            ))

        output = {
            "capture_schema_version": 1,
            "captured_at_utc": captured_timestamp.astimezone(timezone.utc).isoformat(),
            "database": identity,
            "cases": cases,
        }
        if diagnostic_report is not None:
            output["cardinality_diagnostics"] = diagnostic_report
        output_dir.mkdir(parents=True, exist_ok=True)
        filename = f"semantic_ground_truth_{captured_timestamp.astimezone(timezone.utc):%Y%m%dT%H%M%SZ}.json"
        output_path = output_dir / filename
        output_path.write_text(
            json.dumps(output, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        return output_path
    except GroundTruthCaptureError:
        raise
    except Exception as exc:
        raise GroundTruthCaptureError(
            "Ground-truth capture failed before a complete artifact was written."
        ) from exc
    finally:
        try:
            if cursor is not None:
                cursor.close()
        finally:
            if connection is not None:
                try:
                    connection.rollback()
                finally:
                    connection.close()


def main() -> int:
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--case-id",
        action="append",
        dest="case_ids",
        help="Registered case ID; repeat for a batch. Omit for the two-case pilot.",
    )
    args = parser.parse_args()
    try:
        output_path = capture_ground_truth(case_ids=args.case_ids)
    except Exception as exc:
        print(f"Ground-truth capture failed: {type(exc).__name__}.")
        return 1
    print(f"Ground-truth capture written to: {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
