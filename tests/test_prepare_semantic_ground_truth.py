from copy import deepcopy
from datetime import datetime, timezone
from decimal import Decimal
import json
from pathlib import Path

import pytest

import scripts.prepare_semantic_ground_truth as prepare
from ssa.contracts import QueryResult
from ssa.semantic_evaluation import compare_semantics


DATASET_PATH = Path("evaluation/semantic_cases.json")


def synthetic_capture():
    product_rows = [
        [749, "Road-150 Red, 62", {"__type__": "decimal", "value": "3578.2700"}],
        [750, "Road-150 Red, 44", {"__type__": "decimal", "value": "3578.2700"}],
    ] + [
        [index, f"Product {index}", {"__type__": "decimal", "value": f"{1000 - index}.0000"}]
        for index in range(751, 759)
    ]
    order_rows = [[11000 + index, 11 + index % 4] for index in range(109)]
    return {
        "capture_schema_version": 1,
        "captured_at_utc": "2026-11-17T10:39:19+00:00",
        "database": {
            "database_name": "AdventureWorks2025",
            "sql_server_version": "17.0.1000.7",
        },
        "cases": [
            {
                "case_id": "AW2025-004",
                "question": prepare.PILOT_QUESTIONS["AW2025-004"],
                "reference_sql": prepare.PILOT_SQL["AW2025-004"],
                "ordering_policy": "ListPrice descending, ProductID ascending tie-breaker.",
                "captured_result": {
                    "columns": ["ProductID", "Name", "ListPrice"],
                    "rows": product_rows,
                    "row_count": 10,
                    "truncated": False,
                    "top_n_complete": True,
                },
            },
            {
                "case_id": "AW2025-012",
                "question": prepare.PILOT_QUESTIONS["AW2025-012"],
                "reference_sql": prepare.PILOT_SQL["AW2025-012"],
                "ordering_policy": "Count descending, CustomerID ascending.",
                "captured_result": {
                    "columns": ["CustomerID", "SalesOrderCount"],
                    "rows": order_rows,
                    "row_count": 109,
                    "truncated": False,
                    "top_n_complete": None,
                },
            },
        ],
    }


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2), encoding="utf-8")


def write_dataset(path):
    write_json(path, json.loads(DATASET_PATH.read_text(encoding="utf-8")))


def write_pre_promotion_dataset(path):
    data = json.loads(DATASET_PATH.read_text(encoding="utf-8"))
    prior_notes = {
        "AW2025-002": "The sales measure, customer identity, and expected values require business review.",
        "AW2025-003": "The sales measure, customer identity, and expected values require business review.",
        "AW2025-005": "Customer inclusion, zero-order handling, and expected values require business review.",
        "AW2025-001": "The sales measure, customer identity, and expected values require business review.",
        "AW2025-007": "The sales measure, territory inclusion rules, and expected values require business review.",
        "AW2025-008": "The date column, year extraction semantics, and expected values require review.",
        "AW2025-010": "The date column, date boundaries, and sales measure require confirmation before scoring.",
        "AW2025-009": "The order-detail quantity definition, product inclusion, and expected values require review.",
        "AW2025-011": "The product sales measure, joins, and expected values require review.",
        "AW2025-014": "The month grouping, sales measure, and expected values require review.",
        "AW2025-006": "The customer-name source, store precedence, and expected values require review.",
        "AW2025-013": "The NULL subcategory interpretation and expected values require review.",
    }
    for case in data["cases"]:
        if case["case_id"] in prior_notes:
            case.update({
                "review_status": "review_required",
                "review_notes": prior_notes[case["case_id"]],
                "expected_columns": None,
                "required_sql_invariants": [],
                "forbidden_sql_invariants": [],
                "expected_rows": None,
                "expected_row_count": None,
                "order_sensitive": None,
                "numeric_tolerance": None,
            })
    write_json(path, data)


def test_pre_promotion_fixture_explicitly_reopens_large_cases(tmp_path):
    path = tmp_path / "pre_promotion.json"
    write_pre_promotion_dataset(path)
    fixture = json.loads(path.read_text(encoding="utf-8"))
    statuses = {
        case["case_id"]: case["review_status"]
        for case in fixture["cases"]
        if case["case_id"] in {"AW2025-002", "AW2025-003", "AW2025-005"}
    }
    assert statuses == {
        "AW2025-002": "review_required",
        "AW2025-003": "review_required",
        "AW2025-005": "review_required",
    }


def make_proposal(tmp_path):
    capture_path = tmp_path / "capture.json"
    dataset_path = tmp_path / "semantic_cases.json"
    output_dir = tmp_path / "proposals"
    write_json(capture_path, synthetic_capture())
    write_pre_promotion_dataset(dataset_path)
    output_path = prepare.prepare_proposal(capture_path, dataset_path, output_dir)
    return json.loads(output_path.read_text(encoding="utf-8")), output_path


def additional_capture():
    cases = []
    rows_by_id = {
        "AW2025-007": [[1, "Northwest", {"__type__": "decimal", "value": "12.3400"}]],
        "AW2025-008": [[2024, 5]],
        "AW2025-010": [[None]],
    }
    for case_id, rows in rows_by_id.items():
        registered = prepare.REFERENCE_CASES_BY_ID[case_id]
        cases.append({
            "case_id": case_id,
            "question": registered["question"],
            "reference_sql": registered["sql"],
            "ordering_policy": registered["ordering_policy"],
            "captured_result": {
                "columns": registered["expected_columns"],
                "rows": rows,
                "row_count": len(rows),
                "truncated": False,
                "top_n_complete": None,
            },
        })
    return {
        "capture_schema_version": 1,
        "captured_at_utc": "2026-11-17T10:39:19+00:00",
        "database": {
            "database_name": "AdventureWorks2025",
            "sql_server_version": "17.0.1000.7",
        },
        "cases": cases,
    }


def second_batch_capture():
    rows_by_id = {
        "AW2025-001": [[1, {"__type__": "decimal", "value": "1.0000"}]] * 10,
        "AW2025-009": [[1, "Widget", 2147483648]] * 10,
        "AW2025-011": [[1, "Widget", {"__type__": "decimal", "value": "1.234567"}]] * 5,
        "AW2025-014": [[2024, 1, {"__type__": "decimal", "value": "1.0000"}]],
    }
    cases = []
    for case_id, rows in rows_by_id.items():
        registered = prepare.REFERENCE_CASES_BY_ID[case_id]
        cases.append({
            "case_id": case_id,
            "question": registered["question"],
            "reference_sql": registered["sql"],
            "ordering_policy": registered["ordering_policy"],
            "captured_result": {
                "columns": registered["expected_columns"],
                "rows": rows,
                "row_count": len(rows),
                "truncated": False,
                "top_n_complete": registered["top_n"] is not None,
            },
        })
    return {
        "capture_schema_version": 1,
        "captured_at_utc": "2026-11-17T10:39:19+00:00",
        "database": {"database_name": "AdventureWorks2025", "sql_server_version": "17.0.1000.7"},
        "cases": cases,
    }


def third_batch_capture(rows_by_id=None):
    rows_by_id = rows_by_id or {
        "AW2025-006": [
            [100, None, {"__type__": "decimal", "value": "123.4500"}],
            [101, "Alex Smith", {"__type__": "decimal", "value": "123.4500"}],
            [102, "Alex Smith", {"__type__": "decimal", "value": "120.0000"}],
            [103, "Store A", {"__type__": "decimal", "value": "110.0000"}],
            [104, "Store B", {"__type__": "decimal", "value": "100.0000"}],
        ],
        "AW2025-013": [],
    }
    cases = []
    for case_id, rows in rows_by_id.items():
        registered = prepare.REFERENCE_CASES_BY_ID[case_id]
        cases.append({
            "case_id": case_id,
            "question": registered["question"],
            "reference_sql": registered["sql"],
            "ordering_policy": registered["ordering_policy"],
            "captured_result": {
                "columns": registered["expected_columns"],
                "rows": rows,
                "row_count": len(rows),
                "truncated": False,
                "top_n_complete": None if registered["top_n"] is None else len(rows) >= registered["top_n"],
            },
        })
    return {
        "capture_schema_version": 1,
        "captured_at_utc": "2026-11-30T19:00:13+00:00",
        "database": {"database_name": "AdventureWorks2025", "sql_server_version": "17.0.1000.7"},
        "cases": cases,
    }


def large_cardinality_capture():
    rows_by_id = {
        "AW2025-002": [[1, {"__type__": "decimal", "value": "10.0000"}], [2, {"__type__": "decimal", "value": "20.0000"}]],
        "AW2025-003": [[1, {"__type__": "decimal", "value": "11.0000"}], [2, {"__type__": "decimal", "value": "21.0000"}]],
        "AW2025-005": [[1, 2], [2, 1], [3, 0]],
    }
    cases = []
    for case_id, rows in rows_by_id.items():
        registered = prepare.REFERENCE_CASES_BY_ID[case_id]
        cases.append({
            "case_id": case_id,
            "question": registered["question"],
            "reference_sql": registered["sql"],
            "ordering_policy": registered["ordering_policy"],
            "captured_result": {
                "columns": registered["expected_columns"],
                "rows": rows,
                "row_count": len(rows),
                "truncated": False,
                "top_n_complete": None,
                "effective_capture_limit": 20000,
                "complete": True,
                "expected_row_count": len(rows),
            },
        })
    return {
        "capture_schema_version": 1,
        "captured_at_utc": "2026-12-01T12:13:28.487069+00:00",
        "database": {"database_name": "AdventureWorks2025", "sql_server_version": "17.0.1000.7"},
        "cardinality_diagnostics": {
            "diagnostic_schema_version": 1,
            "diagnosed_at_utc": "2026-12-01T12:13:28.487069+00:00",
            "database_name": "AdventureWorks2025",
            "sql_server_version": "17.0.1000.7",
            "customer_count": 3,
            "customers_with_orders": 2,
            "customers_with_zero_orders": 1,
            "sales_order_count": 3,
            "distinct_sales_order_ids": 3,
            "orphan_order_customers": 0,
            "expected_reference_cardinalities": {"AW2025-002": 2, "AW2025-003": 2, "AW2025-005": 3},
            "expected_cardinality_limits": {
                case_id: {"row_count": count, "exceeds_reference_capture_limit": False, "exceeds_assistant_execution_limit": False}
                for case_id, count in {"AW2025-002": 2, "AW2025-003": 2, "AW2025-005": 3}.items()
            },
            "consistency_checks": {
                "sales_order_count_equals_distinct_sales_order_ids": True,
                "orphan_order_customers_equals_zero": True,
                "customer_partition_matches": True,
                "customers_with_orders_do_not_exceed_sales_orders": True,
            },
            "failed_checks": [],
        },
        "cases": cases,
    }


def test_valid_capture_prepares_both_pilot_expectations(tmp_path):
    original_path = tmp_path / "expected_pre_promotion_dataset.json"
    write_pre_promotion_dataset(original_path)
    original = json.loads(original_path.read_text(encoding="utf-8"))
    proposal, output_path = make_proposal(tmp_path)
    cases = {case["case_id"]: case for case in proposal["dataset"]["cases"]}

    assert output_path.name.startswith("semantic_ground_truth_proposal_capture")
    assert cases["AW2025-004"]["expected_columns"] == ["ProductID", "Name", "ListPrice"]
    assert cases["AW2025-004"]["expected_row_count"] == 10
    assert cases["AW2025-004"]["order_sensitive"] is True
    assert cases["AW2025-004"]["required_sql_invariants"] == ["table:Production.Product"]
    assert cases["AW2025-012"]["expected_columns"] == ["CustomerID", "SalesOrderCount"]
    assert cases["AW2025-012"]["expected_row_count"] == 109
    assert cases["AW2025-012"]["order_sensitive"] is False
    assert cases["AW2025-004"]["review_status"] == "review_required"
    assert cases["AW2025-012"]["review_status"] == "review_required"
    for original_case in original["cases"]:
        if original_case["case_id"] not in prepare.PILOT_IDS:
            assert cases[original_case["case_id"]] == original_case


def test_round_trip_correct_query_results_pass_actual_comparator(tmp_path):
    proposal, _ = make_proposal(tmp_path)
    cases = {case["case_id"]: case for case in proposal["dataset"]["cases"]}
    product_case = deepcopy(cases["AW2025-004"])
    product_case["review_status"] = "verified"
    actual_product_rows = [
        [749, "Road-150 Red, 62", Decimal("3578.2700")],
        [750, "Road-150 Red, 44", Decimal("3578.2700")],
    ] + [[index, f"Product {index}", Decimal(f"{1000 - index}.0000")] for index in range(751, 759)]

    outcome = compare_semantics(
        product_case,
        prepare.PILOT_SQL["AW2025-004"],
        QueryResult(
            columns=product_case["expected_columns"],
            rows=actual_product_rows,
            row_count=10,
            max_rows=100,
            truncated=False,
        ),
        True,
    )
    assert outcome.status == "pass"
    assert outcome.semantic_pass is True

    order_case = deepcopy(cases["AW2025-012"])
    order_case["review_status"] = "verified"
    order_rows = [[11000 + index, 11 + index % 4] for index in range(109)]
    order_outcome = compare_semantics(
        order_case,
        prepare.PILOT_SQL["AW2025-012"],
        QueryResult(
            columns=order_case["expected_columns"],
            rows=order_rows,
            row_count=109,
            max_rows=200,
            truncated=False,
        ),
        True,
    )
    assert order_outcome.status == "pass"


def test_incorrect_missing_and_truncated_results_do_not_pass(tmp_path):
    proposal, _ = make_proposal(tmp_path)
    case = deepcopy(next(case for case in proposal["dataset"]["cases"] if case["case_id"] == "AW2025-004"))
    case["review_status"] = "verified"
    good_rows = [[749, "Road-150 Red, 62", Decimal("3578.2700")]] + [
        [index, f"Product {index}", Decimal(f"{1000 - index}.0000")] for index in range(750, 759)
    ]
    incorrect = deepcopy(good_rows)
    incorrect[0][2] = Decimal("0.01")

    failed = compare_semantics(case, case["reference_sql"], QueryResult(columns=case["expected_columns"], rows=incorrect, row_count=10), True)
    missing = compare_semantics(case, case["reference_sql"], None, True)
    truncated = compare_semantics(case, case["reference_sql"], QueryResult(columns=case["expected_columns"], rows=good_rows, row_count=10, truncated=True), True)

    assert failed.status == "fail"
    assert missing.status == "not_evaluated"
    assert truncated.status == "not_evaluated"


def test_decimal_precision_is_preserved_as_explicit_tag(tmp_path):
    proposal, _ = make_proposal(tmp_path)
    case = next(case for case in proposal["dataset"]["cases"] if case["case_id"] == "AW2025-004")
    assert case["expected_rows"][0][2] == {
        "__type__": "decimal",
        "value": "3578.2700",
    }


@pytest.mark.parametrize(
    "mutator, message",
    [
        (lambda data: data["cases"][0]["captured_result"]["rows"][0].__setitem__(2, {"__type__": "decimal", "value": "NaN"}), "Decimal"),
        (lambda data: data["cases"][0]["captured_result"]["rows"][0].__setitem__(2, {"__type__": "money", "value": "1.00"}), "Unsupported"),
        (lambda data: data.update({"database": {"database_name": "Other", "sql_server_version": "17"}}), "AdventureWorks2025"),
        (lambda data: data["cases"][0].update({"question": "wrong"}), "Question"),
        (lambda data: data["cases"][0].update({"reference_sql": "DELETE FROM x"}), "SQL"),
        (lambda data: data["cases"][0]["captured_result"].update({"row_count": 9}), "Row count"),
        (lambda data: data["cases"][0]["captured_result"].update({"truncated": True}), "truncated"),
        (lambda data: data.pop("captured_at_utc", None), "timestamp"),
        (lambda data: data["database"].pop("sql_server_version", None), "version"),
    ],
)
def test_invalid_capture_evidence_fails_closed(tmp_path, mutator, message):
    capture_data = synthetic_capture()
    mutator(capture_data)
    capture_path = tmp_path / "capture.json"
    dataset_path = tmp_path / "semantic_cases.json"
    write_json(capture_path, capture_data)
    write_pre_promotion_dataset(dataset_path)

    with pytest.raises(prepare.GroundTruthPreparationError, match=message):
        prepare.prepare_proposal(capture_path, dataset_path, tmp_path / "output")

    assert not (tmp_path / "output").exists()


def test_large_cardinality_evidence_is_validated_and_not_copied_to_expectations(tmp_path):
    capture_path = tmp_path / "large_capture.json"
    dataset_path = tmp_path / "semantic_cases.json"
    write_json(capture_path, large_cardinality_capture())
    write_pre_promotion_dataset(dataset_path)
    original_capture_bytes = capture_path.read_bytes()
    original_dataset_bytes = dataset_path.read_bytes()
    output = prepare.prepare_proposal(
        capture_path, dataset_path, tmp_path / "output",
        case_ids=["AW2025-002", "AW2025-003", "AW2025-005"],
    )
    proposal = json.loads(output.read_text(encoding="utf-8"))
    large_cases = [
        case for case in proposal["dataset"]["cases"]
        if case["case_id"] in {"AW2025-002", "AW2025-003", "AW2025-005"}
    ]
    assert all("cardinality_diagnostics" not in case for case in large_cases)
    assert proposal["source_capture"]["database_name"] == "AdventureWorks2025"
    for case in large_cases:
        case_id = case["case_id"]
        registered = prepare.REFERENCE_CASES_BY_ID[case_id]
        captured = next(item for item in large_cardinality_capture()["cases"] if item["case_id"] == case_id)
        result = captured["captured_result"]
        assert case["expected_columns"] == registered["expected_columns"]
        assert case["required_sql_invariants"] == registered["required_sql_invariants"]
        assert case["forbidden_sql_invariants"] == registered["forbidden_sql_invariants"]
        assert case["expected_rows"] == result["rows"]
        assert case["expected_row_count"] == result["row_count"]
        assert case["order_sensitive"] == registered["order_sensitive"]
        assert case["numeric_tolerance"] == registered["numeric_tolerance"]
        for capture_only in ("cardinality_diagnostics", "effective_capture_limit", "complete", "truncated", "top_n_complete"):
            assert capture_only not in case
    assert capture_path.read_bytes() == original_capture_bytes
    assert dataset_path.read_bytes() == original_dataset_bytes


def test_large_cardinality_tampered_diagnostic_evidence_is_rejected_without_output(tmp_path):
    capture = large_cardinality_capture()
    capture["cardinality_diagnostics"]["customer_count"] = 4
    capture_path = tmp_path / "large_capture.json"
    dataset_path = tmp_path / "semantic_cases.json"
    write_json(capture_path, capture)
    write_pre_promotion_dataset(dataset_path)
    with pytest.raises(prepare.GroundTruthPreparationError, match="contradictory"):
        prepare.prepare_proposal(
            capture_path, dataset_path, tmp_path / "output",
            case_ids=["AW2025-002", "AW2025-003", "AW2025-005"],
        )
    assert not (tmp_path / "output").exists()


def _assert_large_proposal_rejected(tmp_path, capture, message=None):
    capture_path = tmp_path / "rejected.json"
    dataset_path = tmp_path / "semantic_cases.json"
    write_json(capture_path, capture)
    write_pre_promotion_dataset(dataset_path)
    context = pytest.raises(prepare.GroundTruthPreparationError, match=message) if message else pytest.raises(prepare.GroundTruthPreparationError)
    with context:
        prepare.prepare_proposal(
            capture_path, dataset_path, tmp_path / "output",
            case_ids=["AW2025-002", "AW2025-003", "AW2025-005"],
        )
    assert not (tmp_path / "output").exists()


@pytest.mark.parametrize("mutation", [
    lambda capture: capture.pop("cardinality_diagnostics"),
    lambda capture: capture["cardinality_diagnostics"].update({"diagnostic_schema_version": 2}),
    lambda capture: capture["cardinality_diagnostics"].update({"database_name": "OtherDatabase"}),
    lambda capture: capture["cardinality_diagnostics"].update({"sql_server_version": "OtherVersion"}),
    lambda capture: capture["cardinality_diagnostics"].update({"diagnosed_at_utc": "not-a-timestamp"}),
    lambda capture: capture["cardinality_diagnostics"].update({"diagnosed_at_utc": "2026-12-01T12:13:28+01:00"}),
])
def test_large_proposal_rejects_missing_or_contradictory_diagnostic_provenance(tmp_path, mutation):
    capture = large_cardinality_capture()
    mutation(capture)
    _assert_large_proposal_rejected(tmp_path, capture)


def _internally_failed_large_capture(check_name):
    capture = large_cardinality_capture()
    evidence = capture["cardinality_diagnostics"]
    if check_name == "sales_order_count_equals_distinct_sales_order_ids":
        evidence["distinct_sales_order_ids"] = 2
    elif check_name == "orphan_order_customers_equals_zero":
        evidence["orphan_order_customers"] = 1
    elif check_name == "customer_partition_matches":
        evidence["customer_count"] = 4
    elif check_name == "customers_with_orders_do_not_exceed_sales_orders":
        evidence["sales_order_count"] = 1
        evidence["distinct_sales_order_ids"] = 1
    counts = evidence
    checks = {
        "sales_order_count_equals_distinct_sales_order_ids": counts["sales_order_count"] == counts["distinct_sales_order_ids"],
        "orphan_order_customers_equals_zero": counts["orphan_order_customers"] == 0,
        "customer_partition_matches": (
            counts["customers_with_orders"] + counts["customers_with_zero_orders"] == counts["customer_count"]
            if counts["orphan_order_customers"] == 0 else False
        ),
        "customers_with_orders_do_not_exceed_sales_orders": counts["customers_with_orders"] <= counts["sales_order_count"],
    }
    evidence["consistency_checks"] = checks
    evidence["failed_checks"] = [name for name, passed in checks.items() if not passed]
    evidence["expected_reference_cardinalities"] = {
        "AW2025-002": counts["customers_with_orders"],
        "AW2025-003": counts["customers_with_orders"],
        "AW2025-005": counts["customer_count"],
    }
    for case_id, row_count in evidence["expected_reference_cardinalities"].items():
        evidence["expected_cardinality_limits"][case_id] = {
            "row_count": row_count,
            "exceeds_reference_capture_limit": row_count > 1000,
            "exceeds_assistant_execution_limit": row_count > 100,
        }
    return capture


@pytest.mark.parametrize("check_name", [
    "sales_order_count_equals_distinct_sales_order_ids",
    "orphan_order_customers_equals_zero",
    "customer_partition_matches",
    "customers_with_orders_do_not_exceed_sales_orders",
])
def test_internally_consistent_failed_diagnostic_evidence_is_rejected(tmp_path, check_name):
    capture_path = tmp_path / "failed_diagnostic.json"
    dataset_path = tmp_path / "semantic_cases.json"
    write_json(capture_path, _internally_failed_large_capture(check_name))
    write_pre_promotion_dataset(dataset_path)
    with pytest.raises(prepare.GroundTruthPreparationError, match="did not all pass"):
        prepare.prepare_proposal(
            capture_path, dataset_path, tmp_path / "output",
            case_ids=["AW2025-002", "AW2025-003", "AW2025-005"],
        )
    assert not (tmp_path / "output").exists()


@pytest.mark.parametrize("mutation", [
    lambda evidence: evidence.update({"diagnostic_schema_version": True}),
    lambda evidence: evidence.update({"customer_count": 3.0}),
    lambda evidence: evidence["expected_reference_cardinalities"].update({"AW2025-002": True}),
    lambda evidence: evidence["consistency_checks"].update({"customer_partition_matches": 1}),
    lambda evidence: evidence["expected_cardinality_limits"]["AW2025-002"].update({"row_count": True}),
    lambda evidence: evidence["expected_cardinality_limits"]["AW2025-002"].update({"exceeds_reference_capture_limit": 1}),
    lambda evidence: evidence.update({"failed_checks": ""}),
])
def test_large_diagnostic_evidence_rejects_strict_type_violations(tmp_path, mutation):
    capture = large_cardinality_capture()
    mutation(capture["cardinality_diagnostics"])
    capture_path = tmp_path / "typed.json"
    dataset_path = tmp_path / "semantic_cases.json"
    write_json(capture_path, capture)
    write_pre_promotion_dataset(dataset_path)
    with pytest.raises(prepare.GroundTruthPreparationError):
        prepare.prepare_proposal(
            capture_path, dataset_path, tmp_path / "output",
            case_ids=["AW2025-002", "AW2025-003", "AW2025-005"],
        )
    assert not (tmp_path / "output").exists()


@pytest.mark.parametrize("mutation", [
    lambda result: result.update({"effective_capture_limit": 19999}),
    lambda result: result.update({"effective_capture_limit": 20000.0}),
    lambda result: result.update({"expected_row_count": 1}),
    lambda result: result.update({"expected_row_count": 2.0}),
    lambda result: result.update({"row_count": 1}),
    lambda result: result.update({"row_count": 2.0}),
    lambda result: result.update({"complete": False}),
    lambda result: result.pop("complete"),
    lambda result: result.update({"truncated": True}),
    lambda result: result.update({"top_n_complete": False}),
    lambda result: result["rows"].__setitem__(0, [1, {"__type__": "decimal", "value": "NaN"}]),
    lambda result: result["rows"].__setitem__(0, [1, {"__type__": "decimal", "value": "1.000"}]),
    lambda result: result["rows"].__setitem__(0, [1, {"__type__": "decimal", "value": 1.0}]),
    lambda result: result["rows"].__setitem__(1, [1, {"__type__": "decimal", "value": "20.0000"}]),
])
def test_large_result_evidence_rejects_integrity_and_type_mutations(tmp_path, mutation):
    capture = large_cardinality_capture()
    mutation(capture["cases"][0]["captured_result"])
    capture_path = tmp_path / "result.json"
    dataset_path = tmp_path / "semantic_cases.json"
    write_json(capture_path, capture)
    write_pre_promotion_dataset(dataset_path)
    with pytest.raises(prepare.GroundTruthPreparationError):
        prepare.prepare_proposal(
            capture_path, dataset_path, tmp_path / "output",
            case_ids=["AW2025-002", "AW2025-003", "AW2025-005"],
        )
    assert not (tmp_path / "output").exists()


@pytest.mark.parametrize("value", [True, -1, 1.0, None])
def test_large_proposal_rejects_invalid_order_count_values(tmp_path, value):
    capture = large_cardinality_capture()
    capture["cases"][2]["captured_result"]["rows"][0][1] = value
    capture_path = tmp_path / "count.json"
    dataset_path = tmp_path / "semantic_cases.json"
    write_json(capture_path, capture)
    write_pre_promotion_dataset(dataset_path)
    with pytest.raises(prepare.GroundTruthPreparationError):
        prepare.prepare_proposal(
            capture_path, dataset_path, tmp_path / "output",
            case_ids=["AW2025-002", "AW2025-003", "AW2025-005"],
        )
    assert not (tmp_path / "output").exists()


@pytest.mark.parametrize("mutation", [
    lambda capture: capture["cases"][1]["captured_result"]["rows"].__setitem__(1, [9, {"__type__": "decimal", "value": "21.0000"}]),
    lambda capture: capture["cases"][2]["captured_result"]["rows"].__setitem__(1, [4, 1]),
    lambda capture: capture["cases"][2]["captured_result"]["rows"].__setitem__(0, [1, 3]),
    lambda capture: capture["cases"][2]["captured_result"]["rows"].__setitem__(2, [3, 1]),
])
def test_large_cross_case_and_aggregate_reconciliation_rejects_mismatch(tmp_path, mutation):
    capture = large_cardinality_capture()
    mutation(capture)
    capture_path = tmp_path / "reconcile.json"
    dataset_path = tmp_path / "semantic_cases.json"
    write_json(capture_path, capture)
    write_pre_promotion_dataset(dataset_path)
    with pytest.raises(prepare.GroundTruthPreparationError):
        prepare.prepare_proposal(
            capture_path, dataset_path, tmp_path / "output",
            case_ids=["AW2025-002", "AW2025-003", "AW2025-005"],
        )
    assert not (tmp_path / "output").exists()


@pytest.mark.parametrize("capture_timestamp, diagnostic_timestamp", [
    ("2026-12-01T12:13:28.487069", "2026-12-01T12:13:28.487069+00:00"),
    ("2026-12-01T12:13:28.487069+00:00", "2026-12-01T12:13:28.487069"),
    ("2026-12-01T12:13:28.487069+00:00", "2026-12-01T12:13:29+00:00"),
])
def test_large_timestamp_provenance_requires_utc_ordering(tmp_path, capture_timestamp, diagnostic_timestamp):
    capture = large_cardinality_capture()
    capture["captured_at_utc"] = capture_timestamp
    capture["cardinality_diagnostics"]["diagnosed_at_utc"] = diagnostic_timestamp
    capture_path = tmp_path / "timestamps.json"
    dataset_path = tmp_path / "semantic_cases.json"
    write_json(capture_path, capture)
    write_pre_promotion_dataset(dataset_path)
    with pytest.raises(prepare.GroundTruthPreparationError):
        prepare.prepare_proposal(
            capture_path, dataset_path, tmp_path / "output",
            case_ids=["AW2025-002", "AW2025-003", "AW2025-005"],
        )
    assert not (tmp_path / "output").exists()


def test_approximately_20000_row_proposal_is_valid(tmp_path):
    capture = large_cardinality_capture()
    rows = [[index, {"__type__": "decimal", "value": "1.0000"}] for index in range(20000)]
    capture["cases"][0]["captured_result"]["rows"] = rows
    capture["cases"][0]["captured_result"]["row_count"] = 20000
    capture["cases"][0]["captured_result"]["expected_row_count"] = 20000
    capture["cases"] = [capture["cases"][0]]
    evidence = capture["cardinality_diagnostics"]
    evidence["customer_count"] = 20000
    evidence["customers_with_orders"] = 20000
    evidence["customers_with_zero_orders"] = 0
    evidence["sales_order_count"] = 20000
    evidence["distinct_sales_order_ids"] = 20000
    evidence["expected_reference_cardinalities"] = {
        "AW2025-002": 20000, "AW2025-003": 20000, "AW2025-005": 20000
    }
    evidence["expected_cardinality_limits"] = {
        case_id: {"row_count": 20000, "exceeds_reference_capture_limit": True, "exceeds_assistant_execution_limit": True}
        for case_id in ("AW2025-002", "AW2025-003", "AW2025-005")
    }
    evidence["consistency_checks"] = {
        "sales_order_count_equals_distinct_sales_order_ids": True,
        "orphan_order_customers_equals_zero": True,
        "customer_partition_matches": True,
        "customers_with_orders_do_not_exceed_sales_orders": True,
    }
    evidence["failed_checks"] = []
    capture_path = tmp_path / "large.json"
    dataset_path = tmp_path / "semantic_cases.json"
    write_json(capture_path, capture)
    write_pre_promotion_dataset(dataset_path)
    output = prepare.prepare_proposal(
        capture_path, dataset_path, tmp_path / "output", case_ids=["AW2025-002"]
    )
    proposal = json.loads(output.read_text(encoding="utf-8"))
    case = next(item for item in proposal["dataset"]["cases"] if item["case_id"] == "AW2025-002")
    assert case["expected_row_count"] == 20000


@pytest.mark.parametrize(
    "mutation, message",
    [
        (lambda cases: cases[1].update({"case_id": cases[0]["case_id"]}), "unique"),
        (lambda cases: cases.pop(), "missing"),
        (lambda cases: cases.append({"case_id": "unexpected"}), "unexpected"),
    ],
)
def test_case_identity_is_strictly_validated(tmp_path, mutation, message):
    capture_data = synthetic_capture()
    mutation(capture_data["cases"])
    capture_path = tmp_path / "capture.json"
    dataset_path = tmp_path / "semantic_cases.json"
    write_json(capture_path, capture_data)
    write_dataset(dataset_path)

    with pytest.raises(prepare.GroundTruthPreparationError, match=message):
        prepare.prepare_proposal(capture_path, dataset_path, tmp_path / "output")


def test_unselected_cases_remain_unchanged_and_statuses_are_not_promoted(tmp_path):
    original_path = tmp_path / "expected_pre_promotion_dataset.json"
    write_pre_promotion_dataset(original_path)
    original = json.loads(original_path.read_text(encoding="utf-8"))
    proposal, _ = make_proposal(tmp_path)
    original_cases = {case["case_id"]: case for case in original["cases"]}
    proposal_cases = {case["case_id"]: case for case in proposal["dataset"]["cases"]}

    for case_id, original_case in original_cases.items():
        if case_id not in prepare.PILOT_IDS:
            assert proposal_cases[case_id] == original_case
    assert proposal_cases["AW2025-004"]["review_status"] == "review_required"
    assert proposal_cases["AW2025-012"]["review_status"] == "review_required"
    assert "SSA_ReadOnly" not in json.dumps(proposal)
    assert "SQL_PASSWORD" not in json.dumps(proposal)


def test_provenance_is_recorded_without_sensitive_paths_or_credentials(tmp_path):
    proposal, _ = make_proposal(tmp_path)
    provenance = proposal["source_capture"]

    assert provenance["file_name"] == "capture.json"
    assert provenance["database_name"] == "AdventureWorks2025"
    assert provenance["sql_server_version"] == "17.0.1000.7"
    assert str(tmp_path) not in json.dumps(proposal)


def test_capture_timestamp_is_parseable_and_proposal_is_stable(tmp_path):
    proposal, output_path = make_proposal(tmp_path)
    datetime.fromisoformat(proposal["source_capture"]["captured_at_utc"])
    assert output_path.exists()
    assert output_path.read_text(encoding="utf-8").endswith("\n")


def test_selected_additional_cases_prepare_review_only_expectations(tmp_path):
    original_dataset_path = tmp_path / "pre_promotion_semantic_cases.json"
    write_pre_promotion_dataset(original_dataset_path)
    original_dataset = json.loads(original_dataset_path.read_text(encoding="utf-8"))
    capture_path = tmp_path / "additional.json"
    dataset_path = tmp_path / "semantic_cases.json"
    output_dir = tmp_path / "proposals"
    write_json(capture_path, additional_capture())
    write_pre_promotion_dataset(dataset_path)

    output_path = prepare.prepare_proposal(
        capture_path,
        dataset_path,
        output_dir,
        case_ids=["AW2025-007", "AW2025-008", "AW2025-010"],
    )
    proposal = json.loads(output_path.read_text(encoding="utf-8"))
    cases = {case["case_id"]: case for case in proposal["dataset"]["cases"]}
    assert cases["AW2025-007"]["expected_columns"] == [
        "TerritoryID", "TerritoryName", "TotalSales"
    ]
    assert cases["AW2025-007"]["required_sql_invariants"] == [
        "table:Sales.SalesOrderHeader",
        "table:Sales.SalesTerritory",
        "aggregate:SUM",
    ]
    assert cases["AW2025-008"]["expected_columns"] == [
        "OrderYear", "SalesOrderCount"
    ]
    assert cases["AW2025-010"]["expected_rows"] == [[None]]
    assert all(cases[case_id]["review_status"] == "review_required" for case_id in (
        "AW2025-007", "AW2025-008", "AW2025-010"
    ))
    assert "TotalDue includes tax and freight" in cases["AW2025-007"]["review_notes"]
    assert "AW2025-004" in cases
    assert cases["AW2025-004"]["review_status"] == "verified"
    for original_case in original_dataset["cases"]:
        if original_case["case_id"] not in {"AW2025-007", "AW2025-008", "AW2025-010"}:
            assert cases[original_case["case_id"]] == original_case
    assert json.loads(dataset_path.read_text(encoding="utf-8")) == original_dataset


def test_aw2025_010_multiple_rows_are_rejected_in_proposal_evidence(tmp_path):
    capture_data = additional_capture()
    target = next(case for case in capture_data["cases"] if case["case_id"] == "AW2025-010")
    target["captured_result"]["rows"] = [[None], [None]]
    target["captured_result"]["row_count"] = 2
    capture_path = tmp_path / "additional.json"
    dataset_path = tmp_path / "semantic_cases.json"
    write_json(capture_path, capture_data)
    write_pre_promotion_dataset(dataset_path)

    with pytest.raises(prepare.GroundTruthPreparationError, match="exactly one aggregate row"):
        prepare.prepare_proposal(
            capture_path,
            dataset_path,
            tmp_path / "output",
            case_ids=["AW2025-007", "AW2025-008", "AW2025-010"],
        )
    assert not (tmp_path / "output").exists()


@pytest.mark.parametrize(
    "case_id",
    [
        "AW2025-001", "AW2025-006", "AW2025-007", "AW2025-008", "AW2025-009",
        "AW2025-010", "AW2025-011", "AW2025-013", "AW2025-014",
    ],
)
def test_selected_verified_nonpilot_case_is_rejected_without_proposal(tmp_path, case_id):
    original_dataset = json.loads(DATASET_PATH.read_text(encoding="utf-8"))
    capture_path = tmp_path / "additional.json"
    dataset_path = tmp_path / "semantic_cases.json"
    capture_data = additional_capture()
    capture_data["cases"].extend(
        case for case in second_batch_capture()["cases"]
        if case["case_id"] not in {item["case_id"] for item in capture_data["cases"]}
    )
    capture_data["cases"].extend(
        case for case in third_batch_capture()["cases"]
        if case["case_id"] not in {item["case_id"] for item in capture_data["cases"]}
    )
    capture_data["cases"] = [
        case for case in capture_data["cases"] if case["case_id"] == case_id
    ]
    verified_case = next(
        case for case in original_dataset["cases"] if case["case_id"] == case_id
    )
    verified_case["review_status"] = "verified"
    write_json(capture_path, capture_data)
    write_json(dataset_path, original_dataset)

    with pytest.raises(prepare.GroundTruthPreparationError, match=case_id):
        prepare.prepare_proposal(
            capture_path,
            dataset_path,
            tmp_path / "output",
            case_ids=[case_id],
        )
    assert not (tmp_path / "output").exists()
    assert json.loads(dataset_path.read_text(encoding="utf-8")) == original_dataset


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
def test_ranked_second_batch_proposal_requires_exact_top_count(
    tmp_path, case_id, row_count, expected_success
):
    capture_data = second_batch_capture()
    selected = next(case for case in capture_data["cases"] if case["case_id"] == case_id)
    selected["captured_result"]["rows"] = selected["captured_result"]["rows"][:row_count]
    selected["captured_result"]["row_count"] = row_count
    capture_data["cases"] = [selected]
    capture_path = tmp_path / "second.json"
    dataset_path = tmp_path / "semantic_cases.json"
    output_dir = tmp_path / "output"
    write_json(capture_path, capture_data)
    write_pre_promotion_dataset(dataset_path)

    if expected_success:
        output_path = prepare.prepare_proposal(
            capture_path, dataset_path, output_dir, case_ids=[case_id]
        )
        assert output_path.exists()
    else:
        with pytest.raises(prepare.GroundTruthPreparationError, match=case_id):
            prepare.prepare_proposal(
                capture_path, dataset_path, output_dir, case_ids=[case_id]
            )
        assert not output_dir.exists()


@pytest.mark.parametrize(
    "mutation, message",
    [
        (lambda data: data["cases"].pop(), "missing"),
        (lambda data: data["cases"].append(data["cases"][0].copy()), "unique"),
        (lambda data: data["cases"].__setitem__(0, {**data["cases"][0], "case_id": "AW2025-999"}), "unexpected"),
    ],
)
def test_selected_additional_capture_identity_is_strict(tmp_path, mutation, message):
    capture_data = additional_capture()
    mutation(capture_data)
    capture_path = tmp_path / "additional.json"
    dataset_path = tmp_path / "semantic_cases.json"
    write_json(capture_path, capture_data)
    write_dataset(dataset_path)

    with pytest.raises(prepare.GroundTruthPreparationError, match=message):
        prepare.prepare_proposal(
            capture_path,
            dataset_path,
            tmp_path / "output",
            case_ids=["AW2025-007", "AW2025-008", "AW2025-010"],
        )


def test_selected_second_batch_cases_prepare_review_only_expectations(tmp_path):
    capture_path = tmp_path / "second.json"
    dataset_path = tmp_path / "semantic_cases.json"
    write_json(capture_path, second_batch_capture())
    write_pre_promotion_dataset(dataset_path)
    original = json.loads(dataset_path.read_text(encoding="utf-8"))

    output_path = prepare.prepare_proposal(
        capture_path,
        dataset_path,
        tmp_path / "output",
        case_ids=["AW2025-001", "AW2025-009", "AW2025-011", "AW2025-014"],
    )
    proposal = json.loads(output_path.read_text(encoding="utf-8"))
    cases = {case["case_id"]: case for case in proposal["dataset"]["cases"]}
    assert [cases[case_id]["review_status"] for case_id in (
        "AW2025-001", "AW2025-009", "AW2025-011", "AW2025-014"
    )] == ["review_required"] * 4
    assert cases["AW2025-009"]["expected_rows"][0][2] == 2147483648
    assert cases["AW2025-011"]["expected_rows"][0][2] == {
        "__type__": "decimal", "value": "1.234567"
    }
    assert cases["AW2025-014"]["order_sensitive"] is True
    assert json.loads(dataset_path.read_text(encoding="utf-8")) == original


@pytest.mark.parametrize(
    "row_count, expected_success",
    [(4, False), (5, True), (6, False)],
)
def test_aw2025_006_proposal_requires_exactly_five_rows(
    tmp_path, row_count, expected_success
):
    base_rows = third_batch_capture()["cases"][0]["captured_result"]["rows"]
    rows = (base_rows + [base_rows[-1]])[:row_count]
    capture_path = tmp_path / "third.json"
    dataset_path = tmp_path / "semantic_cases.json"
    output_dir = tmp_path / "output"
    write_json(capture_path, third_batch_capture({"AW2025-006": rows}))
    write_pre_promotion_dataset(dataset_path)
    if expected_success:
        path = prepare.prepare_proposal(
            capture_path, dataset_path, output_dir, case_ids=["AW2025-006"]
        )
        proposal = json.loads(path.read_text(encoding="utf-8"))
        case = next(c for c in proposal["dataset"]["cases"] if c["case_id"] == "AW2025-006")
        assert case["review_status"] == "review_required"
        assert case["expected_rows"][0][1] is None
    else:
        with pytest.raises(prepare.GroundTruthPreparationError, match="AW2025-006"):
            prepare.prepare_proposal(
                capture_path, dataset_path, output_dir, case_ids=["AW2025-006"]
            )
        assert not output_dir.exists()


@pytest.mark.parametrize("rows", [[], [[1, "Widget"]], [[1, "Widget"], [2, "Gadget"]]])
def test_aw2025_013_proposal_accepts_empty_and_variable_results(tmp_path, rows):
    capture_path = tmp_path / "third.json"
    dataset_path = tmp_path / "semantic_cases.json"
    write_json(capture_path, third_batch_capture({"AW2025-013": rows}))
    write_pre_promotion_dataset(dataset_path)
    original = json.loads(dataset_path.read_text(encoding="utf-8"))
    path = prepare.prepare_proposal(
        capture_path, dataset_path, tmp_path / "output", case_ids=["AW2025-013"]
    )
    proposal = json.loads(path.read_text(encoding="utf-8"))
    case = next(c for c in proposal["dataset"]["cases"] if c["case_id"] == "AW2025-013")
    assert case["review_status"] == "review_required"
    assert case["expected_rows"] == rows
    assert case["expected_row_count"] == len(rows)
    assert case["order_sensitive"] is False
    assert json.loads(dataset_path.read_text(encoding="utf-8")) == original


def test_third_batch_proposal_preserves_nullable_names_and_policies(tmp_path):
    capture_path = tmp_path / "third.json"
    dataset_path = tmp_path / "semantic_cases.json"
    write_json(capture_path, third_batch_capture())
    write_pre_promotion_dataset(dataset_path)
    original = json.loads(dataset_path.read_text(encoding="utf-8"))
    path = prepare.prepare_proposal(
        capture_path,
        dataset_path,
        tmp_path / "output",
        case_ids=["AW2025-006", "AW2025-013"],
    )
    cases = {case["case_id"]: case for case in json.loads(path.read_text(encoding="utf-8"))["dataset"]["cases"]}
    assert cases["AW2025-006"]["expected_rows"][0][1] is None
    assert cases["AW2025-006"]["expected_rows"][1][1] == "Alex Smith"
    assert cases["AW2025-006"]["expected_rows"][2][1] == "Alex Smith"
    assert cases["AW2025-006"]["order_sensitive"] is True
    assert cases["AW2025-013"]["expected_rows"] == []
    assert cases["AW2025-013"]["expected_row_count"] == 0
    assert cases["AW2025-013"]["order_sensitive"] is False
    assert json.loads(dataset_path.read_text(encoding="utf-8")) == original


@pytest.mark.parametrize("mutation", [
    lambda case: case.update({"question": "wrong"}),
    lambda case: case.update({"reference_sql": "SELECT 1"}),
    lambda case: case["captured_result"].update({"columns": ["Wrong"]}),
    lambda case: case["captured_result"].update({"truncated": True}),
])
def test_third_batch_proposal_rejects_invalid_evidence(tmp_path, mutation):
    capture_data = third_batch_capture()
    mutation(capture_data["cases"][0])
    capture_path = tmp_path / "third.json"
    dataset_path = tmp_path / "semantic_cases.json"
    write_json(capture_path, capture_data)
    write_pre_promotion_dataset(dataset_path)
    with pytest.raises(prepare.GroundTruthPreparationError):
        prepare.prepare_proposal(
            capture_path,
            dataset_path,
            tmp_path / "output",
            case_ids=["AW2025-006", "AW2025-013"],
        )
    assert not (tmp_path / "output").exists()

