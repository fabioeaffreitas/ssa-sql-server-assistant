import json
import math
import re
from decimal import Decimal
import hashlib
import json
from pathlib import Path

from scripts.run_live_sql_eval import EVALUATION_CASES


DATASET_PATH = Path(__file__).resolve().parents[1] / "evaluation" / "semantic_cases.json"
REQUIRED_FIELDS = {
    "case_id",
    "question",
    "review_status",
    "review_notes",
    "expected_columns",
    "required_sql_invariants",
    "forbidden_sql_invariants",
    "expected_rows",
    "expected_row_count",
    "order_sensitive",
    "numeric_tolerance",
}
ALLOWED_STATUSES = {"review_required", "verified", "excluded"}


def load_dataset():
    return json.loads(DATASET_PATH.read_text(encoding="utf-8"))


def test_dataset_parses_and_has_supported_identity():
    dataset = load_dataset()

    assert dataset["schema_version"] == 1
    assert dataset["dataset_id"] == "adventureworks2025-semantic-v1"
    assert dataset["dataset_id"]


def test_dataset_has_exact_case_count_and_sequential_ids():
    cases = load_dataset()["cases"]

    assert len(cases) == 14
    assert [case["case_id"] for case in cases] == [
        f"AW2025-{index:03d}" for index in range(1, 15)
    ]
    assert len({case["case_id"] for case in cases}) == 14


def test_questions_match_live_evaluator_exactly_and_in_order():
    cases = load_dataset()["cases"]

    assert [case["question"] for case in cases] == EVALUATION_CASES


def test_each_case_has_valid_schema_fields():
    for case in load_dataset()["cases"]:
        assert set(case) == REQUIRED_FIELDS
        assert case["review_status"] in ALLOWED_STATUSES
        assert isinstance(case["question"], str) and case["question"]
        assert isinstance(case["review_notes"], str) and case["review_notes"]
        assert isinstance(case["required_sql_invariants"], list)
        assert all(isinstance(item, str) for item in case["required_sql_invariants"])
        assert isinstance(case["forbidden_sql_invariants"], list)
        assert all(isinstance(item, str) for item in case["forbidden_sql_invariants"])


def test_unknown_expected_values_are_null_and_review_status_is_honest():
    for case in load_dataset()["cases"]:
        if case["review_status"] == "review_required":
            assert case["expected_columns"] is None
            assert case["expected_rows"] is None
            assert case["expected_row_count"] is None
            assert case["numeric_tolerance"] is None
            assert case["required_sql_invariants"] == []
            assert case["forbidden_sql_invariants"] == []
            assert case["review_status"] != "verified"


def test_optional_numeric_and_order_fields_are_valid():
    for case in load_dataset()["cases"]:
        row_count = case["expected_row_count"]
        tolerance = case["numeric_tolerance"]
        order_sensitive = case["order_sensitive"]

        assert row_count is None or (
            isinstance(row_count, int) and not isinstance(row_count, bool) and row_count >= 0
        )
        assert tolerance is None or (
            isinstance(tolerance, (int, float))
            and not isinstance(tolerance, bool)
            and tolerance >= 0
            and math.isfinite(tolerance)
        )
        assert order_sensitive is None or isinstance(order_sensitive, bool)


def test_no_secrets_connection_strings_or_generated_sql_are_present():
    raw = DATASET_PATH.read_text(encoding="utf-8").lower()
    forbidden_patterns = (
        "sql_password",
        "uid=",
        "pwd=",
        "trusted_connection=",
        "select ",
        "insert ",
        "update ",
        "delete ",
        "server=",
        "password",
    )

    assert not any(pattern in raw for pattern in forbidden_patterns)


def test_dataset_contains_exactly_the_fourteen_approved_verified_cases():
    cases = load_dataset()["cases"]

    verified_ids = [case["case_id"] for case in cases if case["review_status"] == "verified"]
    assert verified_ids == [
        "AW2025-001",
        "AW2025-002",
        "AW2025-003",
        "AW2025-004",
        "AW2025-005",
        "AW2025-006",
        "AW2025-007",
        "AW2025-008",
        "AW2025-009",
        "AW2025-010",
        "AW2025-011",
        "AW2025-012",
        "AW2025-013",
        "AW2025-014",
    ]
    assert len(cases) == 14
    assert len(set(case["case_id"] for case in cases)) == 14
    assert len(verified_ids) == 14
    review_ids = [case["case_id"] for case in cases if case["review_status"] == "review_required"]
    assert review_ids == []
    assert sum(case["review_status"] == "review_required" for case in cases) == 0
    assert sum(case["review_status"] == "excluded" for case in cases) == 0
    assert all(case["review_status"] == "verified" for case in cases)


def test_promoted_large_cases_have_exact_reviewed_expectations():
    cases = {case["case_id"]: case for case in load_dataset()["cases"]}
    expected = {
        "AW2025-002": {
            "columns": ["CustomerID", "TotalSales"],
            "invariants": ["table:Sales.SalesOrderHeader", "aggregate:SUM"],
            "rows": 19119,
        },
        "AW2025-003": {
            "columns": ["CustomerID", "TotalSales"],
            "invariants": ["table:Sales.SalesOrderHeader", "aggregate:SUM"],
            "rows": 19119,
        },
        "AW2025-005": {
            "columns": ["CustomerID", "SalesOrderCount"],
            "invariants": ["table:Sales.Customer", "table:Sales.SalesOrderHeader", "aggregate:COUNT"],
            "rows": 19820,
        },
    }
    for case_id, policy in expected.items():
        case = cases[case_id]
        assert case["review_status"] == "verified"
        assert case["expected_columns"] == policy["columns"]
        assert case["required_sql_invariants"] == policy["invariants"]
        assert case["forbidden_sql_invariants"] == []
        assert case["expected_row_count"] == policy["rows"]
        assert len(case["expected_rows"]) == policy["rows"]
        assert case["order_sensitive"] is False
        assert case["numeric_tolerance"] is None
        customer_ids = [row[0] for row in case["expected_rows"]]
        assert all(type(customer_id) is int for customer_id in customer_ids)
        assert len(customer_ids) == len(set(customer_ids))
    subtotal = sum(
        Decimal(row[1]["value"])
        for row in cases["AW2025-002"]["expected_rows"]
    )
    total_due = sum(
        Decimal(row[1]["value"])
        for row in cases["AW2025-003"]["expected_rows"]
    )
    order_counts = cases["AW2025-005"]["expected_rows"]
    assert subtotal == Decimal("109846381.4039")
    assert total_due == Decimal("123216786.1159")
    assert total_due - subtotal == Decimal("13370404.7120")
    assert all(type(row[1]) is int and row[1] >= 0 for row in order_counts)
    assert sum(row[1] for row in order_counts) == 31465
    assert sum(row[1] == 0 for row in order_counts) == 701
    positive_ids = {row[0] for row in order_counts if row[1] > 0}
    assert positive_ids == {row[0] for row in cases["AW2025-002"]["expected_rows"]}
    assert sum(len(case.get("expected_rows") or []) for case in cases.values()) == 58469


def test_first_batch_expectations_are_exact_and_order_insensitive():
    cases = {case["case_id"]: case for case in load_dataset()["cases"]}
    assert cases["AW2025-007"]["expected_columns"] == ["TerritoryID", "TerritoryName", "TotalSales"]
    assert len(cases["AW2025-007"]["expected_rows"]) == 10
    assert cases["AW2025-007"]["required_sql_invariants"] == [
        "table:Sales.SalesOrderHeader", "table:Sales.SalesTerritory", "aggregate:SUM"
    ]
    assert cases["AW2025-007"]["expected_rows"][0][2] == {
        "__type__": "decimal", "value": "18061660.3710"
    }
    assert cases["AW2025-008"]["expected_columns"] == ["OrderYear", "SalesOrderCount"]
    assert cases["AW2025-008"]["expected_rows"] == [[2022, 1692], [2023, 3830], [2024, 14244], [2025, 11699]]
    assert cases["AW2025-008"]["required_sql_invariants"] == [
        "table:Sales.SalesOrderHeader", "aggregate:COUNT"
    ]
    assert cases["AW2025-010"]["expected_columns"] == ["TotalSales"]
    assert cases["AW2025-010"]["expected_rows"] == [[
        {"__type__": "decimal", "value": "49020486.5120"}
    ]]
    assert cases["AW2025-010"]["required_sql_invariants"] == [
        "table:Sales.SalesOrderHeader", "aggregate:SUM"
    ]
    for case_id in ("AW2025-007", "AW2025-008", "AW2025-010"):
        assert cases[case_id]["forbidden_sql_invariants"] == []
        assert cases[case_id]["order_sensitive"] is False
        assert cases[case_id]["numeric_tolerance"] is None


def test_second_batch_expectations_are_exact_and_order_sensitive():
    cases = {case["case_id"]: case for case in load_dataset()["cases"]}
    assert cases["AW2025-001"]["expected_columns"] == ["CustomerID", "TotalSales"]
    assert cases["AW2025-001"]["expected_row_count"] == 10
    assert cases["AW2025-001"]["required_sql_invariants"] == [
        "table:Sales.SalesOrderHeader", "aggregate:SUM", "top:10"
    ]
    assert cases["AW2025-001"]["expected_rows"][-1][1] == {
        "__type__": "decimal", "value": "820383.5466"
    }
    assert cases["AW2025-009"]["expected_columns"] == ["ProductID", "Name", "TotalQuantity"]
    assert cases["AW2025-009"]["expected_row_count"] == 10
    assert cases["AW2025-009"]["expected_rows"][0][2] == 8311
    assert cases["AW2025-009"]["required_sql_invariants"] == [
        "table:Sales.SalesOrderDetail", "table:Production.Product", "aggregate:SUM", "top:10"
    ]
    assert cases["AW2025-011"]["expected_columns"] == ["ProductID", "Name", "TotalSales"]
    assert cases["AW2025-011"]["expected_row_count"] == 5
    assert cases["AW2025-011"]["expected_rows"][0][2] == {
        "__type__": "decimal", "value": "4400592.800400"
    }
    assert cases["AW2025-011"]["required_sql_invariants"] == [
        "table:Sales.SalesOrderDetail", "table:Production.Product", "aggregate:SUM", "top:5"
    ]
    assert cases["AW2025-014"]["expected_columns"] == ["OrderYear", "OrderMonth", "TotalSales"]
    assert cases["AW2025-014"]["expected_row_count"] == 38
    assert cases["AW2025-014"]["expected_rows"][20] == [
        2024, 1, {"__type__": "decimal", "value": "2340061.5521"}
    ]
    assert cases["AW2025-014"]["required_sql_invariants"] == [
        "table:Sales.SalesOrderHeader", "aggregate:SUM"
    ]
    for case_id in ("AW2025-001", "AW2025-009", "AW2025-011", "AW2025-014"):
        assert cases[case_id]["forbidden_sql_invariants"] == []
        assert cases[case_id]["order_sensitive"] is True
        assert cases[case_id]["numeric_tolerance"] is None


def test_second_batch_expectations_have_no_proposal_only_fields_and_reconcile_2024_total():
    cases = {case["case_id"]: case for case in load_dataset()["cases"]}
    monthly_total = sum(
        Decimal(row[2]["value"])
        for row in cases["AW2025-014"]["expected_rows"]
        if row[0] == 2024
    )
    assert monthly_total == Decimal("49020486.5120")
    assert cases["AW2025-010"]["expected_rows"] == [[
        {"__type__": "decimal", "value": "49020486.5120"}
    ]]
    for case_id in ("AW2025-001", "AW2025-009", "AW2025-011", "AW2025-014"):
        assert not {"reference_sql", "ordering_policy", "captured_result"}.intersection(
            cases[case_id]
        )


def test_second_batch_promoted_rows_match_reviewed_evidence_exactly():
    cases = {case["case_id"]: case for case in load_dataset()["cases"]}
    expected_row_digests = {
        "AW2025-001": "d4ed2a4a6989bd02acc533831556fd6002d7e88adcfc6cd9b643d08d77bb300d",
        "AW2025-009": "2370003689626ef60b269e4886e7dc955160dbbe3f3e54f71f9f44ec7ccd1d38",
        "AW2025-011": "22dcd80bb5d7250ed77dd5d31595d6e2ad45117f10c07fdce7c31fb3253e110e",
        "AW2025-014": "5a4d4399048d6c2724c5ebd623601db7df0cd025b912e33b7ac81b182f4ed268",
    }
    for case_id, expected_digest in expected_row_digests.items():
        rows = cases[case_id]["expected_rows"]
        digest = hashlib.sha256(
            json.dumps(rows, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
        ).hexdigest()
        assert digest == expected_digest
    assert all(
        isinstance(row[2], int) and not isinstance(row[2], bool)
        for row in cases["AW2025-009"]["expected_rows"]
    )


def test_third_batch_promoted_rows_are_complete_and_independently_digested():
    cases = {case["case_id"]: case for case in load_dataset()["cases"]}
    assert cases["AW2025-006"]["expected_columns"] == ["CustomerID", "CustomerName", "TotalSales"]
    assert cases["AW2025-006"]["expected_row_count"] == 5
    assert len(cases["AW2025-006"]["expected_rows"]) == 5
    assert cases["AW2025-006"]["expected_rows"][0] == [
        29818, "Brakes and Gears", {"__type__": "decimal", "value": "989184.0820"}
    ]
    assert cases["AW2025-006"]["required_sql_invariants"] == [
        "table:Sales.Customer", "table:Sales.SalesOrderHeader", "table:Sales.Store",
        "table:Person.Person", "aggregate:SUM", "top:5"
    ]
    assert cases["AW2025-013"]["expected_columns"] == ["ProductID", "Name"]
    assert cases["AW2025-013"]["expected_row_count"] == 209
    assert len(cases["AW2025-013"]["expected_rows"]) == 209
    assert cases["AW2025-013"]["expected_rows"][0] == [1, "Adjustable Race"]
    assert cases["AW2025-013"]["expected_rows"][-1] == [679, "Rear Derailleur Cage"]
    assert cases["AW2025-013"]["required_sql_invariants"] == ["table:Production.Product"]
    for case_id in ("AW2025-006", "AW2025-013"):
        assert cases[case_id]["forbidden_sql_invariants"] == []
        assert cases[case_id]["review_status"] == "verified"
        assert cases[case_id]["numeric_tolerance"] is None
    assert cases["AW2025-006"]["order_sensitive"] is True
    assert cases["AW2025-013"]["order_sensitive"] is False
    digests = {
        "AW2025-006": "c74464260088c37e40aa4739b11cf1ad3791188cd69e67230629c5b71b484064",
        "AW2025-013": "c42763ac33697706bdbab74570fd1465fb6b6301a4af6f60b38a5b309db4ac01",
    }
    for case_id, expected_digest in digests.items():
        digest = hashlib.sha256(
            json.dumps(cases[case_id]["expected_rows"], separators=(",", ":"), ensure_ascii=False).encode("utf-8")
        ).hexdigest()
        assert digest == expected_digest


def test_third_batch_expectations_reconcile_and_have_no_proposal_fields():
    cases = {case["case_id"]: case for case in load_dataset()["cases"]}
    assert [
        [row[0], row[2]] for row in cases["AW2025-006"]["expected_rows"]
    ] == cases["AW2025-001"]["expected_rows"][:5]
    assert sum(Decimal(row[2]["value"]) for row in cases["AW2025-014"]["expected_rows"] if row[0] == 2024) == Decimal("49020486.5120")
    for case_id in ("AW2025-006", "AW2025-013"):
        assert not {"reference_sql", "ordering_policy", "captured_result", "source_capture", "proposal_schema_version"}.intersection(cases[case_id])


def test_verified_cases_do_not_contain_proposal_only_fields():
    for case in load_dataset()["cases"]:
        assert not {"reference_sql", "ordering_policy", "captured_result"}.intersection(case)
