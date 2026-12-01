from datetime import datetime, timezone
import json

import pytest

import scripts.diagnose_semantic_ground_truth_cardinality as diagnostic


class FakeCursor:
    def __init__(self, rows_by_sql, columns_by_sql=None, fail_sql=None, identity=None):
        self.rows_by_sql = rows_by_sql
        self.columns_by_sql = columns_by_sql or {}
        self.fail_sql = fail_sql
        self.identity = identity or ("AdventureWorks2025", "SSA_ReadOnly", "17.0.1000.7")
        self.executed = []
        self.fetch_sizes = []
        self.description = []
        self.closed = False
        self._rows = []

    def execute(self, sql):
        self.executed.append(sql)
        if sql == self.fail_sql:
            raise RuntimeError("synthetic execution failure")
        if "DB_NAME()" in sql:
            self.description = [("DatabaseName",), ("LoginName",), ("SQLServerVersion",)]
            self._rows = [self.identity]
            return
        self.description = [
            (column,) for column in self.columns_by_sql.get(sql, self._default_columns(sql))
        ]
        self._rows = list(self.rows_by_sql[sql])

    def _default_columns(self, sql):
        return next(item["columns"] for item in diagnostic.DIAGNOSTICS if item["sql"].strip() == sql.strip())

    def fetchone(self):
        return self._rows[0] if self._rows else None

    def fetchmany(self, size):
        self.fetch_sizes.append(size)
        return self._rows[:size]

    def close(self):
        self.closed = True


class FakeConnection:
    def __init__(self, cursor):
        self._cursor = cursor
        self.rolled_back = False
        self.closed = False

    def cursor(self):
        return self._cursor

    def rollback(self):
        self.rolled_back = True

    def close(self):
        self.closed = True


def configuration(**overrides):
    values = {
        "server": "synthetic",
        "database": "AdventureWorks2025",
        "driver": "synthetic",
        "trusted_connection": False,
        "encrypt": True,
        "trust_server_certificate": True,
        "connection_timeout": 10,
        "query_timeout": 30,
    }
    values.update(overrides)
    return type("Config", (), values)()


@pytest.fixture(autouse=True)
def configured_login(monkeypatch):
    monkeypatch.setenv("SQL_USERNAME", "SSA_ReadOnly")


def make_cursor(values=None, **kwargs):
    values = values or {
        "customer_count": 4,
        "customers_with_orders": 3,
        "customers_with_zero_orders": 1,
        "sales_order_count": 7,
        "distinct_sales_order_ids": 7,
        "orphan_order_customers": 0,
    }
    rows = {
        item["sql"]: [tuple(values[field] for field in item["fields"])]
        for item in diagnostic.DIAGNOSTICS
    }
    return FakeCursor(rows, **kwargs)


def run_with(cursor, **kwargs):
    connection = FakeConnection(cursor)
    report = diagnostic.diagnose_cardinality(
        connection_factory=lambda: connection,
        configuration_validator=lambda: configuration(),
        diagnosed_at=datetime(2026, 12, 1, tzinfo=timezone.utc),
        **kwargs,
    )
    return report, connection


def test_fixed_diagnostics_have_exact_sql_and_columns():
    expected_sql = [
        """SELECT COUNT_BIG(*) AS CustomerCount
FROM Sales.Customer;""",
        """SELECT COUNT_BIG(DISTINCT soh.CustomerID) AS CustomersWithOrders
FROM Sales.SalesOrderHeader AS soh;""",
        """SELECT COUNT_BIG(*) AS CustomersWithZeroOrders
FROM Sales.Customer AS c
LEFT JOIN Sales.SalesOrderHeader AS soh
    ON soh.CustomerID = c.CustomerID
WHERE soh.SalesOrderID IS NULL;""",
        """SELECT
    COUNT_BIG(*) AS SalesOrderCount,
    COUNT_BIG(DISTINCT soh.SalesOrderID) AS DistinctSalesOrderIDs
FROM Sales.SalesOrderHeader AS soh;""",
        """SELECT COUNT_BIG(*) AS OrphanOrderCustomers
FROM Sales.SalesOrderHeader AS soh
LEFT JOIN Sales.Customer AS c
    ON c.CustomerID = soh.CustomerID
WHERE c.CustomerID IS NULL;""",
    ]
    assert [item["name"] for item in diagnostic.DIAGNOSTICS] == [
        "customer_count", "customers_with_orders", "customers_with_zero_orders",
        "sales_order_counts", "orphan_order_customers",
    ]
    assert [item["columns"] for item in diagnostic.DIAGNOSTICS] == [
        ["CustomerCount"], ["CustomersWithOrders"], ["CustomersWithZeroOrders"],
        ["SalesOrderCount", "DistinctSalesOrderIDs"], ["OrphanOrderCustomers"],
    ]
    assert [item["sql"] for item in diagnostic.DIAGNOSTICS] == expected_sql


class SequenceRow:
    """Minimal pyodbc.Row-like sequence that is neither tuple nor list."""

    def __init__(self, *values):
        self._values = values

    def __len__(self):
        return len(self._values)

    def __getitem__(self, index):
        return self._values[index]


def test_pyodbc_style_sequence_row_is_accepted():
    values = {"customer_count": 4, "customers_with_orders": 3,
              "customers_with_zero_orders": 1, "sales_order_count": 7,
              "distinct_sales_order_ids": 7, "orphan_order_customers": 0}
    cursor = make_cursor(values)
    target = diagnostic.DIAGNOSTICS[0]["sql"]
    cursor.rows_by_sql[target] = [SequenceRow(4)]
    report, _ = run_with(cursor)
    assert report["customer_count"] == 4


def test_diagnose_cardinality_on_cursor_reuses_caller_owned_resources():
    cursor = make_cursor()
    report = diagnostic.diagnose_cardinality_on_cursor(
        cursor,
        configuration(),
        diagnosed_at=datetime(2026, 12, 1, tzinfo=timezone.utc),
    )
    assert report["failed_checks"] == []
    assert len(cursor.executed) == 6  # identity plus the five fixed diagnostics
    assert cursor.closed is False


def test_diagnose_cardinality_on_cursor_rejects_failed_consistency_without_cleanup():
    cursor = make_cursor({
        "customer_count": 4,
        "customers_with_orders": 3,
        "customers_with_zero_orders": 1,
        "sales_order_count": 7,
        "distinct_sales_order_ids": 6,
        "orphan_order_customers": 0,
    })
    with pytest.raises(diagnostic.CardinalityConsistencyError):
        diagnostic.diagnose_cardinality_on_cursor(cursor, configuration())
    assert cursor.closed is False


def test_successful_output_derives_counts_and_limit_flags():
    cursor = make_cursor()
    report, connection = run_with(cursor)
    assert report["diagnostic_schema_version"] == 1
    assert report["database_name"] == "AdventureWorks2025"
    assert report["customer_count"] == 4
    assert report["sales_order_count"] == 7
    assert report["expected_reference_cardinalities"] == {
        "AW2025-002": 3, "AW2025-003": 3, "AW2025-005": 4
    }
    assert report["expected_cardinality_limits"]["AW2025-002"]["exceeds_reference_capture_limit"] is False
    assert report["expected_cardinality_limits"]["AW2025-002"]["exceeds_assistant_execution_limit"] is False
    assert report["failed_checks"] == []
    assert all(size == 2 for size in cursor.fetch_sizes)
    assert cursor.closed and connection.rolled_back and connection.closed


@pytest.mark.parametrize("count, capture_exceeds, assistant_exceeds", [
    (0, False, False), (100, False, False), (101, False, True),
    (1000, False, True), (1001, True, True), (2**40, True, True),
])
def test_limit_flags_are_explicit_for_boundaries(count, capture_exceeds, assistant_exceeds):
    values = {"customer_count": count, "customers_with_orders": 0,
              "customers_with_zero_orders": count, "sales_order_count": 0,
              "distinct_sales_order_ids": 0, "orphan_order_customers": 0}
    report, _ = run_with(make_cursor(values))
    flags = report["expected_cardinality_limits"]["AW2025-005"]
    assert flags["exceeds_reference_capture_limit"] is capture_exceeds
    assert flags["exceeds_assistant_execution_limit"] is assistant_exceeds


@pytest.mark.parametrize("field,value", [
    ("customer_count", None), ("customer_count", True),
    ("customer_count", "4"), ("customer_count", 4.0), ("customer_count", -1),
])
def test_invalid_count_values_fail_closed(field, value):
    values = {"customer_count": 4, "customers_with_orders": 3,
              "customers_with_zero_orders": 1, "sales_order_count": 7,
              "distinct_sales_order_ids": 7, "orphan_order_customers": 0}
    values[field] = value
    with pytest.raises(diagnostic.CardinalityDiagnosticError):
        run_with(make_cursor(values))


def test_zero_counts_are_valid():
    values = {"customer_count": 0, "customers_with_orders": 0,
              "customers_with_zero_orders": 0, "sales_order_count": 0,
              "distinct_sales_order_ids": 0, "orphan_order_customers": 0}
    report, _ = run_with(make_cursor(values))
    assert report["failed_checks"] == []


@pytest.mark.parametrize("identity_config", [
    {"database": "OtherDatabase"}, {"trusted_connection": True},
])
def test_database_and_login_identity_protection(identity_config, monkeypatch):
    cursor = make_cursor()
    connection = FakeConnection(cursor)
    with pytest.raises(diagnostic.CardinalityDiagnosticError):
        diagnostic.diagnose_cardinality(
            connection_factory=lambda: connection,
            configuration_validator=lambda: configuration(**identity_config),
        )
    assert not cursor.executed


@pytest.mark.parametrize("identity", [
    ("OtherDatabase", "SSA_ReadOnly", "17.0.1000.7"),
    ("AdventureWorks2025", "OtherLogin", "17.0.1000.7"),
])
def test_returned_database_and_login_identity_mismatch_fails(identity):
    cursor = make_cursor()
    cursor.identity = identity
    connection = FakeConnection(cursor)
    with pytest.raises(diagnostic.CardinalityDiagnosticError):
        diagnostic.diagnose_cardinality(
            connection_factory=lambda: connection,
            configuration_validator=lambda: configuration(),
        )
    assert cursor.closed and connection.closed


def test_wrong_login_fails_before_connection(monkeypatch):
    monkeypatch.setenv("SQL_USERNAME", "wrong")
    with pytest.raises(diagnostic.CardinalityDiagnosticError):
        diagnostic.diagnose_cardinality(
            connection_factory=lambda: pytest.fail("connection should not open"),
            configuration_validator=lambda: configuration(),
        )


@pytest.mark.parametrize("diagnostic_index", range(5))
def test_invalid_columns_missing_row_and_multiple_rows_fail(diagnostic_index):
    cursor = make_cursor()
    target = diagnostic.DIAGNOSTICS[diagnostic_index]
    cursor.columns_by_sql[target["sql"]] = ["Wrong"]
    with pytest.raises(diagnostic.CardinalityDiagnosticError):
        run_with(cursor)

    cursor = make_cursor()
    cursor.rows_by_sql[target["sql"]] = []
    with pytest.raises(diagnostic.CardinalityDiagnosticError):
        run_with(cursor)

    cursor = make_cursor()
    cursor.rows_by_sql[target["sql"]] = cursor.rows_by_sql[target["sql"]] * 2
    with pytest.raises(diagnostic.CardinalityDiagnosticError):
        run_with(cursor)


def test_consistency_failures_report_counts_and_failed_checks():
    values = {"customer_count": 4, "customers_with_orders": 4,
              "customers_with_zero_orders": 1, "sales_order_count": 3,
              "distinct_sales_order_ids": 2, "orphan_order_customers": 1}
    with pytest.raises(diagnostic.CardinalityConsistencyError) as caught:
        run_with(make_cursor(values))
    report = caught.value.report
    assert report["customer_count"] == 4
    assert report["failed_checks"]
    assert report["consistency_checks"]["orphan_order_customers_equals_zero"] is False


def test_query_failure_and_cleanup_are_preserved():
    target = diagnostic.DIAGNOSTICS[2]["sql"]
    cursor = make_cursor(fail_sql=target)
    connection = FakeConnection(cursor)
    with pytest.raises(diagnostic.CardinalityDiagnosticError):
        diagnostic.diagnose_cardinality(
            connection_factory=lambda: connection,
            configuration_validator=lambda: configuration(),
        )
    assert cursor.closed and connection.rolled_back and connection.closed


def test_no_persistent_artifact_or_arbitrary_sql_input(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    cursor = make_cursor()
    report, _ = run_with(cursor)
    assert report
    assert list(tmp_path.iterdir()) == []
    assert not hasattr(diagnostic, "execute_arbitrary_sql")


def test_cli_execution_failure_does_not_disclose_sensitive_exception(monkeypatch, capsys):
    def fail_with_sensitive_cause():
        try:
            raise RuntimeError("SQL_PASSWORD=super-secret; SERVER=private-host")
        except RuntimeError as cause:
            raise diagnostic.CardinalityDiagnosticError("execution failed") from cause

    monkeypatch.setattr(diagnostic, "diagnose_cardinality", fail_with_sensitive_cause)
    assert diagnostic.main([]) == 1
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "super-secret" not in captured.out + captured.err
    assert "private-host" not in captured.out + captured.err


def test_cli_rejects_unexpected_sql_arguments_without_connection(monkeypatch, capsys):
    monkeypatch.setattr(
        diagnostic,
        "diagnose_cardinality",
        lambda: pytest.fail("connection should not open"),
    )
    with pytest.raises(SystemExit):
        diagnostic.main(["--sql", "SELECT 1"])
    captured = capsys.readouterr()
    assert "unrecognized arguments" in captured.err


def test_main_emits_machine_readable_success(monkeypatch, capsys):
    monkeypatch.setattr(diagnostic, "diagnose_cardinality", lambda: {"ok": True})
    assert diagnostic.main([]) == 0
    assert json.loads(capsys.readouterr().out) == {"ok": True}


def test_main_emits_consistency_report_and_nonzero(monkeypatch, capsys):
    report = {"failed_checks": ["x"], "customer_count": 1}
    error = diagnostic.CardinalityConsistencyError(report)
    monkeypatch.setattr(diagnostic, "diagnose_cardinality", lambda: (_ for _ in ()).throw(error))
    assert diagnostic.main([]) == 1
    assert json.loads(capsys.readouterr().out) == report
