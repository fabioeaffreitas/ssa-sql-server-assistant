from datetime import date, datetime, timezone
from decimal import Decimal
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

import scripts.capture_semantic_ground_truth as capture
from ssa.config_validation import SQLConfiguration
from ssa.sql_validator import validate_sql


def configuration(database="AdventureWorks2025", trusted_connection=False):
    return SQLConfiguration(
        server="test-server",
        database=database,
        driver="ODBC Driver 18 for SQL Server",
        trusted_connection=trusted_connection,
        encrypt=True,
        trust_server_certificate=True,
        connection_timeout=10,
        query_timeout=30,
    )


class FakeCursor:
    def __init__(self, result_rows=None, identity=None, failure=None, case_results=None):
        self.result_rows = list(result_rows or [
            [(1, "Widget", Decimal("12.3400"))],
            [],
        ])
        self.identity = identity or ("AdventureWorks2025", "SSA_ReadOnly", "16.0")
        self.failure = failure
        self.case_results = case_results or {}
        self.description = []
        self.executed = []
        self.fetch_sizes = []
        self.closed = False
        self._current_rows = []
        self._identity_pending = False

    def execute(self, sql):
        if self.failure is not None:
            raise self.failure
        self.executed.append(sql)
        if "DB_NAME()" in sql:
            self.description = [("DatabaseName",), ("LoginName",), ("SQLServerVersion",)]
            self._current_rows = [self.identity]
            self._identity_pending = True
            return
        if "SalesOrderDetail" in sql and "OrderQty" in sql:
            self.description = [("ProductID",), ("Name",), ("TotalQuantity",)]
            self._current_rows = self.case_results.get("AW2025-009", [])
            return
        elif "SalesOrderDetail" in sql and "LineTotal" in sql:
            self.description = [("ProductID",), ("Name",), ("TotalSales",)]
            self._current_rows = self.case_results.get("AW2025-011", [])
            return
        elif "SalesTerritory" in sql:
            self.description = [("TerritoryID",), ("TerritoryName",), ("TotalSales",)]
            self._current_rows = self.case_results.get("AW2025-007", [])
            return
        elif "DATEPART(MONTH" in sql:
            self.description = [("OrderYear",), ("OrderMonth",), ("TotalSales",)]
            self._current_rows = self.case_results.get("AW2025-014", [])
            return
        elif "DATEPART(YEAR" in sql:
            self.description = [("OrderYear",), ("SalesOrderCount",)]
            self._current_rows = self.case_results.get("AW2025-008", [])
            return
        elif "20240101" in sql:
            self.description = [("TotalSales",)]
            self._current_rows = self.case_results.get("AW2025-010", [])
            return
        elif "Sales.Store" in sql and "Person.Person" in sql:
            self.description = [("CustomerID",), ("CustomerName",), ("TotalSales",)]
            self._current_rows = self.case_results.get("AW2025-006", [])
            return
        elif "ProductSubcategoryID IS NULL" in sql:
            self.description = [("ProductID",), ("Name",)]
            self._current_rows = self.case_results.get("AW2025-013", [])
            return
        elif "SUM(soh.TotalDue)" in sql:
            self.description = [("CustomerID",), ("TotalSales",)]
            self._current_rows = self.case_results.get("AW2025-001", [])
            return
        elif len(self.executed) == 2:
            self.description = [("ProductID",), ("Name",), ("ListPrice",)]
        else:
            self.description = [("CustomerID",), ("SalesOrderCount",)]
        index = len(self.executed) - 2
        self._current_rows = self.result_rows[index]

    def fetchone(self):
        return self._current_rows[0] if self._current_rows else None

    def fetchmany(self, size):
        self.fetch_sizes.append(size)
        return self._current_rows[:size]

    def close(self):
        self.closed = True


class FakeConnection:
    def __init__(self, cursor):
        self.fake_cursor = cursor
        self.rollback_called = False
        self.closed = False

    def cursor(self):
        return self.fake_cursor

    def rollback(self):
        self.rollback_called = True

    def close(self):
        self.closed = True


class LargeCardinalityCursor(FakeCursor):
    def __init__(self, case_results, counts):
        super().__init__(case_results=case_results)
        self.counts = counts

    def execute(self, sql):
        if "COUNT_BIG(*) AS CustomerCount" in sql:
            self.description = [("CustomerCount",)]
            self._current_rows = [(self.counts["customer_count"],)]
            self.executed.append(sql)
        elif "COUNT_BIG(DISTINCT soh.CustomerID)" in sql:
            self.description = [("CustomersWithOrders",)]
            self._current_rows = [(self.counts["customers_with_orders"],)]
            self.executed.append(sql)
        elif "CustomersWithZeroOrders" in sql:
            self.description = [("CustomersWithZeroOrders",)]
            self._current_rows = [(self.counts["customers_with_zero_orders"],)]
            self.executed.append(sql)
        elif "SalesOrderCount" in sql and "DistinctSalesOrderIDs" in sql:
            self.description = [("SalesOrderCount",), ("DistinctSalesOrderIDs",)]
            self._current_rows = [(
                self.counts["sales_order_count"],
                self.counts["distinct_sales_order_ids"],
            )]
            self.executed.append(sql)
        elif "OrphanOrderCustomers" in sql:
            self.description = [("OrphanOrderCustomers",)]
            self._current_rows = [(self.counts["orphan_order_customers"],)]
            self.executed.append(sql)
        elif "SUM(soh.SubTotal)" in sql:
            self.description = [("CustomerID",), ("TotalSales",)]
            self._current_rows = self.case_results.get("AW2025-002", [])
            self.executed.append(sql)
        elif "SUM(soh.TotalDue)" in sql and "GROUP BY soh.CustomerID" in sql:
            self.description = [("CustomerID",), ("TotalSales",)]
            self._current_rows = self.case_results.get("AW2025-003", [])
            self.executed.append(sql)
        elif "COUNT(soh.SalesOrderID)" in sql and "Sales.Customer" in sql:
            self.description = [("CustomerID",), ("SalesOrderCount",)]
            self._current_rows = self.case_results.get("AW2025-005", [])
            self.executed.append(sql)
        else:
            super().execute(sql)


def run_capture(tmp_path, monkeypatch, cursor):
    monkeypatch.setenv("SQL_USERNAME", "SSA_ReadOnly")
    connection = FakeConnection(cursor)
    path = capture.capture_ground_truth(
        tmp_path,
        connection_factory=lambda: connection,
        configuration_validator=lambda: configuration(),
        captured_at=datetime(2026, 11, 17, 12, 0, tzinfo=timezone.utc),
    )
    return path, connection


def test_reference_cases_are_exact_and_select_only():
    assert capture.PILOT_CASE_IDS == (
        "AW2025-004",
        "AW2025-012",
    )
    assert set(capture.REFERENCE_CASES_BY_ID) == {
        "AW2025-001", "AW2025-004", "AW2025-007", "AW2025-008",
        "AW2025-006", "AW2025-009", "AW2025-010", "AW2025-011", "AW2025-012",
        "AW2025-013", "AW2025-014", "AW2025-002", "AW2025-003", "AW2025-005",
    }
    assert [capture.REFERENCE_CASES_BY_ID[case_id]["question"] for case_id in (
        "AW2025-004", "AW2025-012", "AW2025-007", "AW2025-008", "AW2025-001",
        "AW2025-009", "AW2025-010", "AW2025-011", "AW2025-014", "AW2025-006",
        "AW2025-013"
    )] == [
        "Show the 10 most expensive products by list price.",
        "Show customers with more than 10 sales orders.",
        "Show total sales by sales territory.",
        "Show the number of sales orders per year.",
        "Show the top 10 customers by total sales.",
        "Show the top 10 products by total quantity sold.",
        "Show total sales for orders placed in 2024.",
        "Show the top 5 products by total sales.",
        "Show total sales by month.",
        "Show the top 5 customers by total sales, including their names.",
        "Show products that have no product subcategory.",
    ]
    for case in capture.REFERENCE_CASES:
        assert validate_sql(case["sql"]) == case["sql"].strip()
        assert case["sql"].lstrip().upper().startswith("SELECT")


def test_large_registry_matches_authoritative_questions_order_and_policies():
    authoritative = json.loads(Path("evaluation/semantic_cases.json").read_text(encoding="utf-8"))
    authoritative_by_id = {case["case_id"]: case for case in authoritative["cases"]}
    assert [case["case_id"] for case in capture.REFERENCE_CASES[-3:]] == [
        "AW2025-002", "AW2025-003", "AW2025-005"
    ]
    for case_id in ("AW2025-002", "AW2025-003", "AW2025-005"):
        registered = capture.REFERENCE_CASES_BY_ID[case_id]
        assert registered["question"] == authoritative_by_id[case_id]["question"]
        expected_columns = (
            ["CustomerID", "TotalSales"]
            if case_id != "AW2025-005"
            else ["CustomerID", "SalesOrderCount"]
        )
        assert registered["expected_columns"] == expected_columns
        assert registered["order_sensitive"] is False
        assert registered["numeric_tolerance"] is None
        assert registered["forbidden_sql_invariants"] == []
        assert "top:" not in " ".join(registered["required_sql_invariants"])
    assert capture.REFERENCE_CASES_BY_ID["AW2025-002"]["sql"] == """SELECT soh.CustomerID, SUM(soh.SubTotal) AS TotalSales
FROM Sales.SalesOrderHeader AS soh
GROUP BY soh.CustomerID
ORDER BY soh.CustomerID ASC;"""
    assert capture.REFERENCE_CASES_BY_ID["AW2025-003"]["sql"] == """SELECT soh.CustomerID, SUM(soh.TotalDue) AS TotalSales
FROM Sales.SalesOrderHeader AS soh
GROUP BY soh.CustomerID
ORDER BY soh.CustomerID ASC;"""
    assert capture.REFERENCE_CASES_BY_ID["AW2025-005"]["sql"] == """SELECT c.CustomerID, COUNT(soh.SalesOrderID) AS SalesOrderCount
FROM Sales.Customer AS c
LEFT JOIN Sales.SalesOrderHeader AS soh
    ON soh.CustomerID = c.CustomerID
GROUP BY c.CustomerID
ORDER BY c.CustomerID ASC;"""


def test_default_capture_selects_only_the_two_pilot_cases():
    assert [case["case_id"] for case in capture.select_reference_cases()] == list(
        capture.PILOT_CASE_IDS
    )


def test_large_cases_bind_diagnostics_once_and_reconcile_sets(tmp_path, monkeypatch):
    cursor = LargeCardinalityCursor(
        {
            "AW2025-002": [(1, Decimal("10.0000")), (2, Decimal("20.0000"))],
            "AW2025-003": [(1, Decimal("11.0000")), (2, Decimal("21.0000"))],
            "AW2025-005": [(1, 2), (2, 1), (3, 0)],
        },
        {
            "customer_count": 3,
            "customers_with_orders": 2,
            "customers_with_zero_orders": 1,
            "sales_order_count": 3,
            "distinct_sales_order_ids": 3,
            "orphan_order_customers": 0,
        },
    )
    monkeypatch.setenv("SQL_USERNAME", "SSA_ReadOnly")
    connection = FakeConnection(cursor)
    factory_calls = []

    def connection_factory():
        factory_calls.append(True)
        return connection

    path = capture.capture_ground_truth(
        tmp_path,
        connection_factory=connection_factory,
        configuration_validator=lambda: configuration(),
        case_ids=["AW2025-002", "AW2025-003", "AW2025-005"],
    )
    document = json.loads(path.read_text(encoding="utf-8"))
    assert len(factory_calls) == 1
    assert len(cursor.executed) == 1 + 5 + 3
    assert sum("DB_NAME()" in sql for sql in cursor.executed) == 1
    assert sum("COUNT_BIG" in sql or "OrphanOrderCustomers" in sql for sql in cursor.executed) == 5
    assert cursor.fetch_sizes[-3:] == [20001, 20001, 20001]
    assert document["cardinality_diagnostics"]["expected_reference_cardinalities"] == {
        "AW2025-002": 2, "AW2025-003": 2, "AW2025-005": 3
    }
    assert document["cases"][0]["captured_result"]["effective_capture_limit"] == 20000
    assert document["cases"][0]["captured_result"]["rows"][0][1] == {
        "__type__": "decimal", "value": "10.0000"
    }
    assert cursor.closed is True
    assert connection.rollback_called is True
    assert connection.closed is True


def _assert_large_capture_failure(tmp_path, cursor, case_ids, message, monkeypatch):
    monkeypatch.setenv("SQL_USERNAME", "SSA_ReadOnly")
    connection = FakeConnection(cursor)
    with pytest.raises(capture.GroundTruthCaptureError, match=message):
        capture.capture_ground_truth(
            tmp_path,
            connection_factory=lambda: connection,
            configuration_validator=lambda: configuration(),
            captured_at=datetime(2026, 12, 1, 12, 14, tzinfo=timezone.utc),
            diagnosed_at=datetime(2026, 12, 1, 12, 13, tzinfo=timezone.utc),
            case_ids=case_ids,
        )
    assert list(tmp_path.iterdir()) == []
    assert cursor.closed is True
    assert connection.rollback_called is True
    assert connection.closed is True


def _small_large_counts():
    return {
        "customer_count": 3,
        "customers_with_orders": 2,
        "customers_with_zero_orders": 1,
        "sales_order_count": 3,
        "distinct_sales_order_ids": 3,
        "orphan_order_customers": 0,
    }


def test_large_capture_rejects_fresh_cardinality_vs_reference_mismatch(tmp_path, monkeypatch):
    cursor = LargeCardinalityCursor(
        {"AW2025-002": [(1, Decimal("10.0000"))]}, _small_large_counts()
    )
    _assert_large_capture_failure(tmp_path, cursor, ["AW2025-002"], "expected exactly 2", monkeypatch)


def test_large_capture_rejects_duplicate_customer_ids(tmp_path, monkeypatch):
    cursor = LargeCardinalityCursor(
        {"AW2025-002": [(1, Decimal("10.0000")), (1, Decimal("20.0000"))]}, _small_large_counts()
    )
    _assert_large_capture_failure(tmp_path, cursor, ["AW2025-002"], "duplicate CustomerID", monkeypatch)


def test_failed_diagnostics_prevent_all_reference_queries(tmp_path, monkeypatch):
    counts = _small_large_counts()
    counts["distinct_sales_order_ids"] = 2
    cursor = LargeCardinalityCursor({}, counts)
    _assert_large_capture_failure(tmp_path, cursor, ["AW2025-002"], "Fresh cardinality diagnostics failed", monkeypatch)
    assert not any("SubTotal" in sql or "TotalDue" in sql for sql in cursor.executed)


def test_aw2025_005_zero_order_population_mismatch_fails_closed(tmp_path, monkeypatch):
    cursor = LargeCardinalityCursor(
        {"AW2025-005": [(1, 2), (2, 1), (3, 1)]}, _small_large_counts()
    )
    _assert_large_capture_failure(tmp_path, cursor, ["AW2025-005"], "zero-order population", monkeypatch)


def test_aw2025_005_aggregate_order_count_mismatch_fails_closed(tmp_path, monkeypatch):
    cursor = LargeCardinalityCursor(
        {"AW2025-005": [(1, 2), (2, 2), (3, 0)]}, _small_large_counts()
    )
    _assert_large_capture_failure(tmp_path, cursor, ["AW2025-005"], "order-count total", monkeypatch)


def test_aw2025_002_and_003_customer_sets_must_match(tmp_path, monkeypatch):
    cursor = LargeCardinalityCursor(
        {
            "AW2025-002": [(1, Decimal("10.0000")), (2, Decimal("20.0000"))],
            "AW2025-003": [(1, Decimal("11.0000")), (9, Decimal("21.0000"))],
        }, _small_large_counts()
    )
    _assert_large_capture_failure(tmp_path, cursor, ["AW2025-002", "AW2025-003"], "CustomerID sets differ", monkeypatch)


def test_represented_customer_sets_must_match_aw2025_005_positive_ids(tmp_path, monkeypatch):
    cursor = LargeCardinalityCursor(
        {
            "AW2025-002": [(1, Decimal("10.0000")), (2, Decimal("20.0000"))],
            "AW2025-005": [(1, 2), (4, 1), (3, 0)],
        }, _small_large_counts()
    )
    _assert_large_capture_failure(tmp_path, cursor, ["AW2025-002", "AW2025-005"], "positive-order", monkeypatch)


def test_later_large_case_failure_writes_no_partial_artifact(tmp_path, monkeypatch):
    cursor = LargeCardinalityCursor(
        {
            "AW2025-002": [(1, Decimal("10.0000")), (2, Decimal("20.0000"))],
            "AW2025-003": [(1, Decimal("11.0000")), (1, Decimal("21.0000"))],
        }, _small_large_counts()
    )
    _assert_large_capture_failure(tmp_path, cursor, ["AW2025-002", "AW2025-003"], "duplicate CustomerID", monkeypatch)


def test_large_case_diagnostic_ceiling_rejects_before_reference_query(tmp_path, monkeypatch):
    cursor = LargeCardinalityCursor(
        {},
        {
            "customer_count": 20001,
            "customers_with_orders": 20001,
            "customers_with_zero_orders": 0,
            "sales_order_count": 20001,
            "distinct_sales_order_ids": 20001,
            "orphan_order_customers": 0,
        },
    )
    monkeypatch.setenv("SQL_USERNAME", "SSA_ReadOnly")
    with pytest.raises(capture.GroundTruthCaptureError, match="20,000-row ceiling"):
        capture.capture_ground_truth(
            tmp_path,
            connection_factory=lambda: FakeConnection(cursor),
            configuration_validator=lambda: configuration(),
            case_ids=["AW2025-002"],
        )
    assert not any("SubTotal" in sql for sql in cursor.executed)
    assert list(tmp_path.iterdir()) == []


def test_large_case_exact_20000_rows_is_accepted_when_diagnostics_agree(tmp_path, monkeypatch):
    rows = [(index, Decimal("1.0000")) for index in range(20000)]
    counts = {
        "customer_count": 20000,
        "customers_with_orders": 20000,
        "customers_with_zero_orders": 0,
        "sales_order_count": 20000,
        "distinct_sales_order_ids": 20000,
        "orphan_order_customers": 0,
    }
    cursor = LargeCardinalityCursor({"AW2025-002": rows}, counts)
    monkeypatch.setenv("SQL_USERNAME", "SSA_ReadOnly")
    path = capture.capture_ground_truth(
        tmp_path,
        connection_factory=lambda: FakeConnection(cursor),
        configuration_validator=lambda: configuration(),
        captured_at=datetime(2026, 12, 1, 12, 14, tzinfo=timezone.utc),
        diagnosed_at=datetime(2026, 12, 1, 12, 13, tzinfo=timezone.utc),
        case_ids=["AW2025-002"],
    )
    document = json.loads(path.read_text(encoding="utf-8"))
    assert document["cases"][0]["captured_result"]["row_count"] == 20000
    assert cursor.fetch_sizes[-1] == 20001


def test_large_case_20001_rows_is_rejected_when_diagnostics_allow_20000(tmp_path, monkeypatch):
    rows = [(index, Decimal("1.0000")) for index in range(20001)]
    counts = {
        "customer_count": 20000,
        "customers_with_orders": 20000,
        "customers_with_zero_orders": 0,
        "sales_order_count": 20000,
        "distinct_sales_order_ids": 20000,
        "orphan_order_customers": 0,
    }
    cursor = LargeCardinalityCursor({"AW2025-002": rows}, counts)
    monkeypatch.setenv("SQL_USERNAME", "SSA_ReadOnly")
    with pytest.raises(capture.GroundTruthCaptureError, match="20,000 rows"):
        capture.capture_ground_truth(
            tmp_path,
            connection_factory=lambda: FakeConnection(cursor),
            configuration_validator=lambda: configuration(),
            captured_at=datetime(2026, 12, 1, 12, 14, tzinfo=timezone.utc),
            diagnosed_at=datetime(2026, 12, 1, 12, 13, tzinfo=timezone.utc),
            case_ids=["AW2025-002"],
        )
    assert cursor.fetch_sizes[-1] == 20001
    assert list(tmp_path.iterdir()) == []


def test_small_only_capture_does_not_run_cardinality_diagnostics(tmp_path, monkeypatch):
    cursor = FakeCursor(result_rows=[[(1, "Widget", Decimal("12.3400"))], [(7, 11)]])
    monkeypatch.setenv("SQL_USERNAME", "SSA_ReadOnly")
    run_capture(tmp_path, monkeypatch, cursor)
    assert not any("COUNT_BIG" in sql for sql in cursor.executed)
    assert cursor.fetch_sizes == [1001, 1001]


class PyodbcStyleRow:
    def __init__(self, values):
        self.values = values

    def __len__(self):
        return len(self.values)

    def __getitem__(self, index):
        return self.values[index]


class BrokenPositionalRow:
    def __len__(self):
        return 2

    def __getitem__(self, index):
        raise IndexError("synthetic positional access failure")


def test_large_validation_accepts_pyodbc_style_sequence_rows():
    observation = capture._validate_large_rows(
        "AW2025-002",
        [PyodbcStyleRow((7, Decimal("1.0000")))],
        1,
    )
    assert observation["customer_ids"] == {7}


@pytest.mark.parametrize("row", [object(), PyodbcStyleRow((1,)), PyodbcStyleRow((1, 2, 3))])
def test_large_validation_normalizes_malformed_positional_rows(row):
    with pytest.raises(capture.GroundTruthCaptureError, match="malformed"):
        capture._validate_large_rows("AW2025-005", [row], 1)


@pytest.mark.parametrize("row", [BrokenPositionalRow()])
def test_large_validation_normalizes_two_column_positional_access_failure(row):
    with pytest.raises(capture.GroundTruthCaptureError, match="malformed"):
        capture._validate_large_rows("AW2025-005", [row], 1)


@pytest.mark.parametrize("customer_id", [None, True, 1.0, "1"])
def test_large_validation_rejects_invalid_customer_ids(customer_id):
    with pytest.raises(capture.GroundTruthCaptureError, match="CustomerID"):
        capture._validate_large_rows("AW2025-005", [(customer_id, 0)], 1)


@pytest.mark.parametrize("value", [None, Decimal("1.00"), Decimal("NaN"), Decimal("Infinity"), 1.0])
def test_large_validation_rejects_invalid_monetary_values(value):
    with pytest.raises(capture.GroundTruthCaptureError, match="monetary"):
        capture._validate_large_rows("AW2025-002", [(1, value)], 1)


@pytest.mark.parametrize("value", [True, -1, 1.0, None])
def test_large_validation_rejects_invalid_order_counts(value):
    with pytest.raises(capture.GroundTruthCaptureError, match="order count"):
        capture._validate_large_rows("AW2025-005", [(1, value)], 1)


def test_explicit_case_selection_is_deterministic_and_rejects_bad_ids():
    assert [case["case_id"] for case in capture.select_reference_cases(
        ["AW2025-010", "AW2025-007", "AW2025-008"]
    )] == ["AW2025-010", "AW2025-007", "AW2025-008"]
    for selection, message in ((["AW2025-999"], "Unknown"), (["AW2025-007", "AW2025-007"], "Duplicate"), ([], "At least one")):
        with pytest.raises(capture.GroundTruthCaptureError, match=message):
            capture.select_reference_cases(selection)


def test_explicit_second_batch_selection_is_supported():
    assert [case["case_id"] for case in capture.select_reference_cases(
        ["AW2025-014", "AW2025-001", "AW2025-011", "AW2025-009"]
    )] == ["AW2025-014", "AW2025-001", "AW2025-011", "AW2025-009"]


def test_third_batch_selection_is_supported_individually_and_together():
    assert [case["case_id"] for case in capture.select_reference_cases(["AW2025-006"])] == [
        "AW2025-006"
    ]
    assert [case["case_id"] for case in capture.select_reference_cases(["AW2025-013"])] == [
        "AW2025-013"
    ]
    assert [case["case_id"] for case in capture.select_reference_cases(
        ["AW2025-006", "AW2025-013"]
    )] == ["AW2025-006", "AW2025-013"]


def test_third_batch_registry_definitions_are_exact():
    customer = capture.REFERENCE_CASES_BY_ID["AW2025-006"]
    product = capture.REFERENCE_CASES_BY_ID["AW2025-013"]
    assert customer["expected_columns"] == ["CustomerID", "CustomerName", "TotalSales"]
    assert customer["top_n"] == 5
    assert customer["expected_row_count"] == 5
    assert customer["required_sql_invariants"] == [
        "table:Sales.Customer", "table:Sales.SalesOrderHeader",
        "table:Sales.Store", "table:Person.Person", "aggregate:SUM", "top:5"
    ]
    assert product["expected_columns"] == ["ProductID", "Name"]
    assert product["top_n"] is None
    assert product["expected_row_count"] is None
    assert product["required_sql_invariants"] == ["table:Production.Product"]
    assert customer["sql"] == """SELECT TOP (5)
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
    c.CustomerID ASC;"""
    assert product["sql"] == """SELECT
    p.ProductID,
    p.Name
FROM Production.Product AS p
WHERE p.ProductSubcategoryID IS NULL
ORDER BY
    p.ProductID ASC;"""
    for case in (customer, product):
        assert case["forbidden_sql_invariants"] == []
        assert case["numeric_tolerance"] is None
    assert customer["order_sensitive"] is True
    assert product["order_sensitive"] is False


def test_second_batch_capture_preserves_shapes_decimal_and_large_integer(tmp_path, monkeypatch):
    cursor = FakeCursor(case_results={
        "AW2025-001": [(100, Decimal("123.4500"))] * 10,
        "AW2025-009": [(1, "Widget", 2147483648)] * 10,
        "AW2025-011": [(1, "Widget", Decimal("12.345678"))] * 5,
        "AW2025-014": [(2024, 1, Decimal("1.0000")), (2024, 2, Decimal("2.0000"))],
    })
    monkeypatch.setenv("SQL_USERNAME", "SSA_ReadOnly")
    path = capture.capture_ground_truth(
        tmp_path,
        connection_factory=lambda: FakeConnection(cursor),
        configuration_validator=lambda: configuration(),
        captured_at=datetime(2026, 11, 17, 12, 0, tzinfo=timezone.utc),
        case_ids=["AW2025-001", "AW2025-009", "AW2025-011", "AW2025-014"],
    )
    document = json.loads(path.read_text(encoding="utf-8"))
    assert [case["case_id"] for case in document["cases"]] == [
        "AW2025-001", "AW2025-009", "AW2025-011", "AW2025-014"
    ]
    assert document["cases"][0]["captured_result"]["row_count"] == 10
    assert document["cases"][1]["captured_result"]["rows"][0][2] == 2147483648
    assert document["cases"][2]["captured_result"]["rows"][0][2] == {
        "__type__": "decimal", "value": "12.345678"
    }
    assert document["cases"][3]["captured_result"]["row_count"] == 2


@pytest.mark.parametrize(
    "row_count, expected_success",
    [(4, False), (5, True), (6, False)],
)
def test_aw2025_006_capture_requires_exactly_five_rows(
    tmp_path, monkeypatch, row_count, expected_success
):
    row = (100, None, Decimal("123.4500"))
    cursor = FakeCursor(case_results={"AW2025-006": [row] * row_count})
    monkeypatch.setenv("SQL_USERNAME", "SSA_ReadOnly")
    if expected_success:
        path = capture.capture_ground_truth(
            tmp_path,
            connection_factory=lambda: FakeConnection(cursor),
            configuration_validator=lambda: configuration(),
            case_ids=["AW2025-006"],
        )
        document = json.loads(path.read_text(encoding="utf-8"))
        assert document["cases"][0]["captured_result"]["rows"][0] == [
            100, None, {"__type__": "decimal", "value": "123.4500"}
        ]
    else:
        with pytest.raises(capture.GroundTruthCaptureError, match="AW2025-006"):
            capture.capture_ground_truth(
                tmp_path,
                connection_factory=lambda: FakeConnection(cursor),
                configuration_validator=lambda: configuration(),
                case_ids=["AW2025-006"],
            )
        assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("rows", [[], [(1, "Widget")], [(1, "Widget"), (2, "Gadget")]])
def test_aw2025_013_capture_accepts_empty_and_variable_results(tmp_path, monkeypatch, rows):
    cursor = FakeCursor(case_results={"AW2025-013": rows})
    monkeypatch.setenv("SQL_USERNAME", "SSA_ReadOnly")
    path = capture.capture_ground_truth(
        tmp_path,
        connection_factory=lambda: FakeConnection(cursor),
        configuration_validator=lambda: configuration(),
        case_ids=["AW2025-013"],
    )
    document = json.loads(path.read_text(encoding="utf-8"))
    result = document["cases"][0]["captured_result"]
    assert result["columns"] == ["ProductID", "Name"]
    assert result["rows"] == [list(row) for row in rows]
    assert result["top_n_complete"] is None


@pytest.mark.parametrize(
    "case_id, row_count, expected_success",
    [
        ("AW2025-001", 9, False),
        ("AW2025-001", 10, True),
        ("AW2025-001", 11, False),
        ("AW2025-009", 9, False),
        ("AW2025-009", 10, True),
        ("AW2025-009", 11, False),
        ("AW2025-011", 4, False),
        ("AW2025-011", 5, True),
        ("AW2025-011", 6, False),
    ],
)
def test_ranked_second_batch_requires_exact_top_count(
    tmp_path, monkeypatch, case_id, row_count, expected_success
):
    row = {
        "AW2025-001": (1, Decimal("1.0000")),
        "AW2025-009": (1, "Widget", 1),
        "AW2025-011": (1, "Widget", Decimal("1.000000")),
    }[case_id]
    cursor = FakeCursor(case_results={case_id: [row] * row_count})
    monkeypatch.setenv("SQL_USERNAME", "SSA_ReadOnly")
    if expected_success:
        path = capture.capture_ground_truth(
            tmp_path,
            connection_factory=lambda: FakeConnection(cursor),
            configuration_validator=lambda: configuration(),
            case_ids=[case_id],
        )
        assert path.exists()
    else:
        with pytest.raises(capture.GroundTruthCaptureError, match=case_id):
            capture.capture_ground_truth(
                tmp_path,
                connection_factory=lambda: FakeConnection(cursor),
                configuration_validator=lambda: configuration(),
                case_ids=[case_id],
            )
        assert list(tmp_path.iterdir()) == []


def test_single_case_capture_uses_only_the_selected_registered_case(tmp_path, monkeypatch):
    cursor = FakeCursor(case_results={"AW2025-008": [[2024, 5]]})
    monkeypatch.setenv("SQL_USERNAME", "SSA_ReadOnly")
    path = capture.capture_ground_truth(
        tmp_path,
        connection_factory=lambda: FakeConnection(cursor),
        configuration_validator=lambda: configuration(),
        captured_at=datetime(2026, 11, 17, 12, 0, tzinfo=timezone.utc),
        case_ids=["AW2025-008"],
    )
    document = json.loads(path.read_text(encoding="utf-8"))
    assert [case["case_id"] for case in document["cases"]] == ["AW2025-008"]


def test_three_case_capture_preserves_columns_decimal_and_null(tmp_path, monkeypatch):
    cursor = FakeCursor(case_results={
        "AW2025-007": [(1, "Northwest", Decimal("12.3400")), (None, "[Unassigned]", Decimal("0.0000"))],
        "AW2025-008": [(2023, 4), (2024, 5)],
        "AW2025-010": [(None,)],
    })
    monkeypatch.setenv("SQL_USERNAME", "SSA_ReadOnly")
    path = capture.capture_ground_truth(
        tmp_path,
        connection_factory=lambda: FakeConnection(cursor),
        configuration_validator=lambda: configuration(),
        captured_at=datetime(2026, 11, 17, 12, 0, tzinfo=timezone.utc),
        case_ids=["AW2025-007", "AW2025-008", "AW2025-010"],
    )
    document = json.loads(path.read_text(encoding="utf-8"))
    assert [case["case_id"] for case in document["cases"]] == [
        "AW2025-007", "AW2025-008", "AW2025-010"
    ]
    assert document["cases"][0]["captured_result"]["rows"][0][2] == {
        "__type__": "decimal", "value": "12.3400"
    }
    assert document["cases"][0]["captured_result"]["rows"][1][0] is None
    assert document["cases"][2]["captured_result"]["row_count"] == 1


def test_invalid_explicit_selection_is_rejected_before_connection(tmp_path, monkeypatch):
    monkeypatch.setenv("SQL_USERNAME", "SSA_ReadOnly")
    calls = []
    with pytest.raises(capture.GroundTruthCaptureError, match="Unknown"):
        capture.capture_ground_truth(
            tmp_path,
            connection_factory=lambda: calls.append(True),
            configuration_validator=lambda: configuration(),
            case_ids=["AW2025-999"],
        )
    assert calls == []


@pytest.mark.parametrize(
    "case_ids, message",
    [(["AW2025-007", "AW2025-007"], "Duplicate"), ([], "At least one")],
)
def test_duplicate_or_empty_capture_selection_is_rejected_before_connection(
    tmp_path, monkeypatch, case_ids, message
):
    monkeypatch.setenv("SQL_USERNAME", "SSA_ReadOnly")
    calls = []
    with pytest.raises(capture.GroundTruthCaptureError, match=message):
        capture.capture_ground_truth(
            tmp_path,
            connection_factory=lambda: calls.append(True),
            configuration_validator=lambda: configuration(),
            case_ids=case_ids,
        )
    assert calls == []


def test_selected_result_column_mismatch_fails_closed(tmp_path, monkeypatch):
    monkeypatch.setenv("SQL_USERNAME", "SSA_ReadOnly")
    cursor = FakeCursor(case_results={"AW2025-010": [(Decimal("1.00"),)]})
    cursor.result_rows = []
    original_execute = cursor.execute
    def execute_with_wrong_columns(sql):
        original_execute(sql)
        if "20240101" in sql:
            cursor.description = [("WrongColumn",)]
    cursor.execute = execute_with_wrong_columns
    with pytest.raises(capture.GroundTruthCaptureError, match="unexpected columns"):
        capture.capture_ground_truth(
            tmp_path,
            connection_factory=lambda: FakeConnection(cursor),
            configuration_validator=lambda: configuration(),
            case_ids=["AW2025-010"],
        )
    assert list(tmp_path.iterdir()) == []


def test_aw2025_010_multiple_rows_are_rejected_during_capture(tmp_path, monkeypatch):
    monkeypatch.setenv("SQL_USERNAME", "SSA_ReadOnly")
    cursor = FakeCursor(case_results={"AW2025-010": [(Decimal("1.00"),), (Decimal("2.00"),)]})
    with pytest.raises(capture.GroundTruthCaptureError, match="exactly one aggregate row"):
        capture.capture_ground_truth(
            tmp_path,
            connection_factory=lambda: FakeConnection(cursor),
            configuration_validator=lambda: configuration(),
            case_ids=["AW2025-010"],
        )
    assert list(tmp_path.iterdir()) == []


def test_capture_writes_complete_results_and_serializes_decimal_dates(tmp_path, monkeypatch):
    cursor = FakeCursor(result_rows=[
        [
            (1, "Widget", Decimal("12.3400")),
            (2, "Gadget", Decimal("9.5000")),
        ],
        [
            (7, 11),
        ],
    ])
    path, connection = run_capture(tmp_path, monkeypatch, cursor)

    document = json.loads(path.read_text(encoding="utf-8"))
    assert document["database"] == {
        "database_name": "AdventureWorks2025",
        "sql_server_version": "16.0",
    }
    assert len(document["cases"]) == 2
    assert document["cases"][0]["captured_result"]["row_count"] == 2
    assert document["cases"][0]["captured_result"]["truncated"] is False
    assert document["cases"][0]["captured_result"]["top_n_complete"] is False
    assert document["cases"][0]["captured_result"]["rows"][0][2] == {
        "__type__": "decimal",
        "value": "12.3400",
    }
    assert document["cases"][1]["captured_result"]["rows"] == [[7, 11]]
    assert "SSA_ReadOnly" not in path.read_text(encoding="utf-8")
    assert connection.fake_cursor.closed is True
    assert connection.rollback_called is True
    assert connection.closed is True


def test_empty_results_are_captured_without_being_confused_with_unknown(tmp_path, monkeypatch):
    cursor = FakeCursor(result_rows=[[], []])
    path, _ = run_capture(tmp_path, monkeypatch, cursor)

    document = json.loads(path.read_text(encoding="utf-8"))
    assert document["cases"][0]["captured_result"]["rows"] == []
    assert document["cases"][0]["captured_result"]["row_count"] == 0
    assert document["cases"][1]["captured_result"]["rows"] == []


def test_safety_limit_fails_without_silent_truncation(tmp_path, monkeypatch):
    cursor = FakeCursor(result_rows=[[], [(index, 11) for index in range(capture.SAFETY_ROW_LIMIT + 1)]])
    monkeypatch.setenv("SQL_USERNAME", "SSA_ReadOnly")
    connection = FakeConnection(cursor)

    with pytest.raises(capture.GroundTruthCaptureError, match="safety limit"):
        capture.capture_ground_truth(
            tmp_path,
            connection_factory=lambda: connection,
            configuration_validator=lambda: configuration(),
        )

    assert list(tmp_path.iterdir()) == []
    assert cursor.closed is True
    assert connection.closed is True


def test_wrong_database_is_rejected_before_connection(tmp_path, monkeypatch):
    monkeypatch.setenv("SQL_USERNAME", "SSA_ReadOnly")
    calls = []

    with pytest.raises(capture.GroundTruthCaptureError, match="AdventureWorks2025"):
        capture.capture_ground_truth(
            tmp_path,
            connection_factory=lambda: calls.append(True),
            configuration_validator=lambda: configuration(database="OtherDatabase"),
        )

    assert calls == []


def test_wrong_authentication_mode_is_rejected_before_connection(tmp_path, monkeypatch):
    monkeypatch.setenv("SQL_USERNAME", "SSA_ReadOnly")
    calls = []

    with pytest.raises(capture.GroundTruthCaptureError, match="SQL authentication"):
        capture.capture_ground_truth(
            tmp_path,
            connection_factory=lambda: calls.append(True),
            configuration_validator=lambda: configuration(trusted_connection=True),
        )

    assert calls == []


def test_wrong_read_only_login_is_rejected_before_connection(tmp_path, monkeypatch):
    monkeypatch.setenv("SQL_USERNAME", "other_user")
    calls = []

    with pytest.raises(capture.GroundTruthCaptureError, match="SQL_USERNAME"):
        capture.capture_ground_truth(
            tmp_path,
            connection_factory=lambda: calls.append(True),
            configuration_validator=lambda: configuration(),
        )

    assert calls == []


def test_identity_mismatch_fails_and_cleans_up(tmp_path, monkeypatch):
    monkeypatch.setenv("SQL_USERNAME", "SSA_ReadOnly")
    cursor = FakeCursor(identity=("OtherDatabase", "SSA_ReadOnly", "16.0"))
    connection = FakeConnection(cursor)

    with pytest.raises(capture.GroundTruthCaptureError, match="required AdventureWorks2025"):
        capture.capture_ground_truth(
            tmp_path,
            connection_factory=lambda: connection,
            configuration_validator=lambda: configuration(),
        )

    assert cursor.closed is True
    assert connection.rollback_called is True
    assert connection.closed is True
    assert list(tmp_path.iterdir()) == []


def test_sql_failure_is_safe_and_does_not_write_partial_output(tmp_path, monkeypatch):
    monkeypatch.setenv("SQL_USERNAME", "SSA_ReadOnly")
    cursor = FakeCursor(failure=RuntimeError("driver details must not escape"))
    connection = FakeConnection(cursor)

    with pytest.raises(capture.GroundTruthCaptureError, match="capture failed"):
        capture.capture_ground_truth(
            tmp_path,
            connection_factory=lambda: connection,
            configuration_validator=lambda: configuration(),
        )

    assert list(tmp_path.iterdir()) == []
    assert cursor.closed is True
    assert connection.closed is True


def test_datetime_serialization_is_json_compatible():
    assert capture._json_value(date(2025, 1, 2)) == {
        "__type__": "date",
        "value": "2025-01-02",
    }
    assert capture._json_value(datetime(2025, 1, 2, 3, 4)) == {
        "__type__": "datetime",
        "value": "2025-01-02T03:04:00",
    }


def test_script_has_no_assistant_or_provider_entry_point():
    assert not hasattr(capture, "ask")
    assert not hasattr(capture, "OllamaProvider")
    assert not hasattr(capture, "ChromaSchemaRetriever")


def test_direct_script_import_bootstrap_resolves_local_ssa_without_capture(tmp_path):
    script = Path(capture.__file__).resolve()
    code = (
        "import runpy, sys; "
        "namespace = runpy.run_path(sys.argv[1], run_name='direct_import_test'); "
        "assert namespace['EXPECTED_DATABASE'] == 'AdventureWorks2025'; "
        "assert 'ssa.config_validation' in sys.modules"
    )
    environment = os.environ.copy()
    environment.pop("PYTHONPATH", None)

    completed = subprocess.run(
        [sys.executable, "-c", code, str(script)],
        cwd=tmp_path,
        env=environment,
        capture_output=True,
        text=True,
        check=False,
    )

    assert completed.returncode == 0, completed.stderr
    assert "Ground-truth capture written" not in completed.stdout
