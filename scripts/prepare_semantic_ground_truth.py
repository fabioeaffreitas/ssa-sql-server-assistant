"""Prepare a review-only semantic dataset proposal from captured evidence.

The proposal preserves precise JSON scalar tags used by capture artifacts,
including ``{"__type__": "decimal", "value": "3578.2700"}``. The comparator
documents and decodes these tags without converting monetary values to floats.
"""

import argparse
from copy import deepcopy
from datetime import datetime
from decimal import Decimal, InvalidOperation
import json
from pathlib import Path
from typing import Any

from scripts.capture_semantic_ground_truth import (
    GroundTruthCaptureError,
    LARGE_CARDINALITY_CASE_IDS,
    LARGE_CARDINALITY_LIMIT,
    PILOT_CASE_IDS,
    REFERENCE_CASES,
    REFERENCE_CASES_BY_ID,
    select_reference_cases,
)


CAPTURE_SCHEMA_VERSION = 1
PROPOSAL_SCHEMA_VERSION = 1
EXPECTED_DATABASE = "AdventureWorks2025"
PILOT_IDS = PILOT_CASE_IDS
PILOT_QUESTIONS = {case["case_id"]: case["question"] for case in REFERENCE_CASES}
PILOT_SQL = {case["case_id"]: case["sql"].strip() for case in REFERENCE_CASES}
PILOT_COLUMNS = {
    "AW2025-004": ["ProductID", "Name", "ListPrice"],
    "AW2025-012": ["CustomerID", "SalesOrderCount"],
}
PILOT_ROW_COUNTS = {"AW2025-004": 10, "AW2025-012": 109}
ASSISTANT_EXECUTION_LIMIT = 100
DIAGNOSTIC_CHECK_NAMES = (
    "sales_order_count_equals_distinct_sales_order_ids",
    "orphan_order_customers_equals_zero",
    "customer_partition_matches",
    "customers_with_orders_do_not_exceed_sales_orders",
)
DIAGNOSTIC_EVIDENCE_KEYS = {
    "diagnostic_schema_version", "diagnosed_at_utc", "database_name",
    "sql_server_version", "customer_count", "customers_with_orders",
    "customers_with_zero_orders", "sales_order_count",
    "distinct_sales_order_ids", "orphan_order_customers",
    "expected_reference_cardinalities", "expected_cardinality_limits",
    "consistency_checks", "failed_checks",
}


def _registered_case(case_id: str) -> dict[str, Any]:
    try:
        return REFERENCE_CASES_BY_ID[case_id]
    except KeyError as exc:
        raise GroundTruthPreparationError(
            f"Unknown registered reference case ID: {case_id}."
        ) from exc


class GroundTruthPreparationError(ValueError):
    """Raised when captured evidence is incomplete or inconsistent."""


def _load_json(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError) as exc:
        raise GroundTruthPreparationError(
            "Capture or semantic dataset JSON is missing or malformed."
        ) from exc
    if not isinstance(value, dict):
        raise GroundTruthPreparationError("JSON root must be an object.")
    return value


def _validate_tagged_value(value: Any) -> None:
    if value is None or isinstance(value, (str, int, float, bool)):
        return
    if isinstance(value, list):
        for item in value:
            _validate_tagged_value(item)
        return
    if isinstance(value, dict):
        if set(value) != {"__type__", "value"}:
            raise GroundTruthPreparationError("Unsupported captured value object.")
        value_type = value["__type__"]
        raw_value = value["value"]
        if value_type == "decimal":
            if not isinstance(raw_value, str):
                raise GroundTruthPreparationError("Decimal tag value must be text.")
            try:
                decimal_value = Decimal(raw_value)
            except (InvalidOperation, ValueError) as exc:
                raise GroundTruthPreparationError("Invalid Decimal tag.") from exc
            if not decimal_value.is_finite():
                raise GroundTruthPreparationError("Decimal tag must be finite.")
            return
        if value_type == "date":
            if not isinstance(raw_value, str):
                raise GroundTruthPreparationError("Date tag value must be text.")
            try:
                datetime.strptime(raw_value, "%Y-%m-%d")
            except ValueError as exc:
                raise GroundTruthPreparationError("Invalid date tag.") from exc
            return
        if value_type == "datetime":
            if not isinstance(raw_value, str):
                raise GroundTruthPreparationError("Datetime tag value must be text.")
            try:
                datetime.fromisoformat(raw_value)
            except ValueError as exc:
                raise GroundTruthPreparationError("Invalid datetime tag.") from exc
            return
        raise GroundTruthPreparationError("Unsupported captured value type.")
    raise GroundTruthPreparationError("Unsupported captured value type.")


def _validate_diagnostic_evidence(
    capture: dict[str, Any], selected_ids: tuple[str, ...]
) -> dict[str, Any] | None:
    """Independently verify fresh large-case diagnostic provenance."""

    large_ids = set(selected_ids) & set(LARGE_CARDINALITY_CASE_IDS)
    evidence = capture.get("cardinality_diagnostics")
    if not large_ids:
        return None
    if not isinstance(evidence, dict):
        raise GroundTruthPreparationError("Large-cardinality diagnostic evidence is missing.")
    if (
        isinstance(evidence.get("diagnostic_schema_version"), bool)
        or not isinstance(evidence.get("diagnostic_schema_version"), int)
        or evidence.get("diagnostic_schema_version") != 1
    ):
        raise GroundTruthPreparationError("Unsupported diagnostic evidence schema version.")
    if set(evidence) != DIAGNOSTIC_EVIDENCE_KEYS:
        raise GroundTruthPreparationError("Diagnostic evidence keys are incomplete or unexpected.")
    for field in ("diagnosed_at_utc", "database_name", "sql_server_version"):
        if not isinstance(evidence.get(field), str) or not evidence[field]:
            raise GroundTruthPreparationError("Diagnostic provenance is incomplete.")
    try:
        diagnosed_at = datetime.fromisoformat(evidence["diagnosed_at_utc"])
    except ValueError as exc:
        raise GroundTruthPreparationError("Diagnostic timestamp is invalid.") from exc
    capture_at = datetime.fromisoformat(capture["captured_at_utc"])
    if (
        diagnosed_at.tzinfo is None
        or diagnosed_at.utcoffset() is None
        or diagnosed_at.utcoffset().total_seconds() != 0
        or capture_at.tzinfo is None
        or capture_at.utcoffset() is None
        or capture_at.utcoffset().total_seconds() != 0
    ):
        raise GroundTruthPreparationError("Capture and diagnostic timestamps must be timezone-aware UTC.")
    if diagnosed_at > capture_at:
        raise GroundTruthPreparationError("Diagnostic timestamp is after capture timestamp.")
    database = capture["database"]
    if evidence["database_name"] != database["database_name"]:
        raise GroundTruthPreparationError("Diagnostic database identity disagrees with capture identity.")
    if evidence["sql_server_version"] != database["sql_server_version"]:
        raise GroundTruthPreparationError("Diagnostic SQL Server identity disagrees with capture identity.")
    count_fields = (
        "customer_count", "customers_with_orders", "customers_with_zero_orders",
        "sales_order_count", "distinct_sales_order_ids", "orphan_order_customers",
    )
    counts = {}
    for field in count_fields:
        value = evidence.get(field)
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise GroundTruthPreparationError("Diagnostic counts are invalid.")
        counts[field] = value
    checks = {
        "sales_order_count_equals_distinct_sales_order_ids": counts["sales_order_count"] == counts["distinct_sales_order_ids"],
        "orphan_order_customers_equals_zero": counts["orphan_order_customers"] == 0,
        "customer_partition_matches": (
            counts["customers_with_orders"] + counts["customers_with_zero_orders"] == counts["customer_count"]
            if counts["orphan_order_customers"] == 0 else False
        ),
        "customers_with_orders_do_not_exceed_sales_orders": counts["customers_with_orders"] <= counts["sales_order_count"],
    }
    supplied_checks = evidence.get("consistency_checks")
    if (
        not isinstance(supplied_checks, dict)
        or set(supplied_checks) != set(DIAGNOSTIC_CHECK_NAMES)
        or any(type(supplied_checks[name]) is not bool for name in DIAGNOSTIC_CHECK_NAMES)
        or supplied_checks != checks
    ):
        raise GroundTruthPreparationError("Diagnostic consistency evidence is contradictory.")
    expected_failed_checks = [name for name in DIAGNOSTIC_CHECK_NAMES if not checks[name]]
    failed_checks = evidence.get("failed_checks")
    if (
        not isinstance(failed_checks, list)
        or any(type(name) is not str for name in failed_checks)
        or failed_checks != expected_failed_checks
    ):
        raise GroundTruthPreparationError("Diagnostic failed-check evidence is contradictory.")
    if any(not passed for passed in checks.values()):
        raise GroundTruthPreparationError("Diagnostic consistency checks did not all pass.")
    expected = {
        "AW2025-002": counts["customers_with_orders"],
        "AW2025-003": counts["customers_with_orders"],
        "AW2025-005": counts["customer_count"],
    }
    supplied_expected = evidence.get("expected_reference_cardinalities")
    if (
        not isinstance(supplied_expected, dict)
        or set(supplied_expected) != set(expected)
        or any(
            isinstance(supplied_expected[case_id], bool)
            or not isinstance(supplied_expected[case_id], int)
            or supplied_expected[case_id] < 0
            for case_id in expected
        )
        or supplied_expected != expected
    ):
        raise GroundTruthPreparationError("Diagnostic derived cardinalities are contradictory.")
    expected_limits = {
        case_id: {
            "row_count": row_count,
            "exceeds_reference_capture_limit": row_count > 1000,
            "exceeds_assistant_execution_limit": row_count > ASSISTANT_EXECUTION_LIMIT,
        }
        for case_id, row_count in expected.items()
    }
    supplied_limits = evidence.get("expected_cardinality_limits")
    if (
        not isinstance(supplied_limits, dict)
        or set(supplied_limits) != set(expected_limits)
        or any(
            not isinstance(supplied_limits[case_id], dict)
            or set(supplied_limits[case_id]) != {
                "row_count", "exceeds_reference_capture_limit",
                "exceeds_assistant_execution_limit",
            }
            or isinstance(supplied_limits[case_id]["row_count"], bool)
            or not isinstance(supplied_limits[case_id]["row_count"], int)
            or supplied_limits[case_id]["row_count"] < 0
            or type(supplied_limits[case_id]["exceeds_reference_capture_limit"]) is not bool
            or type(supplied_limits[case_id]["exceeds_assistant_execution_limit"]) is not bool
            for case_id in expected_limits
        )
        or supplied_limits != expected_limits
    ):
        raise GroundTruthPreparationError("Diagnostic cardinality limits are contradictory.")
    for case_id in large_ids:
        if expected[case_id] > LARGE_CARDINALITY_LIMIT:
            raise GroundTruthPreparationError(
                f"{case_id} diagnostic cardinality exceeds the {LARGE_CARDINALITY_LIMIT}-row ceiling."
            )
    return evidence


def _validate_large_result(
    case_id: str,
    result: dict[str, Any],
    expected_row_count: int,
) -> dict[str, Any]:
    expected_result_keys = {
        "columns", "rows", "row_count", "truncated", "top_n_complete",
        "effective_capture_limit", "complete", "expected_row_count",
    }
    if set(result) != expected_result_keys:
        raise GroundTruthPreparationError(f"{case_id} result evidence keys are incomplete or unexpected.")
    if (
        isinstance(result.get("effective_capture_limit"), bool)
        or not isinstance(result.get("effective_capture_limit"), int)
        or result.get("effective_capture_limit") != LARGE_CARDINALITY_LIMIT
    ):
        raise GroundTruthPreparationError(f"{case_id} capture ceiling is invalid.")
    if type(result.get("complete")) is not bool or result.get("complete") is not True:
        raise GroundTruthPreparationError(f"{case_id} evidence is incomplete or truncated.")
    if type(result.get("truncated")) is not bool or result.get("truncated") is not False:
        raise GroundTruthPreparationError(f"{case_id} evidence is incomplete or truncated.")
    if type(result.get("top_n_complete")) is not type(None):
        raise GroundTruthPreparationError(f"{case_id} TOP evidence is invalid.")
    if (
        isinstance(result.get("expected_row_count"), bool)
        or not isinstance(result.get("expected_row_count"), int)
        or result.get("expected_row_count") < 0
        or result.get("expected_row_count") != expected_row_count
    ):
        raise GroundTruthPreparationError(f"{case_id} expected cardinality is missing or contradictory.")
    rows = result.get("rows")
    if (
        not isinstance(result.get("row_count"), int)
        or isinstance(result.get("row_count"), bool)
        or result.get("row_count") < 0
        or not isinstance(rows, list)
        or result.get("row_count") != len(rows)
        or len(rows) != expected_row_count
    ):
        raise GroundTruthPreparationError(f"{case_id} captured row count is incomplete.")
    ids: set[int] = set()
    zero_ids: set[int] = set()
    total_order_count = 0
    for row in rows:
        if not isinstance(row, list) or len(row) != 2:
            raise GroundTruthPreparationError(f"{case_id} contains malformed rows.")
        customer_id, value = row
        if isinstance(customer_id, bool) or not isinstance(customer_id, int) or customer_id in ids:
            raise GroundTruthPreparationError(f"{case_id} contains invalid or duplicate CustomerID values.")
        ids.add(customer_id)
        if case_id in {"AW2025-002", "AW2025-003"}:
            if (
                not isinstance(value, dict)
                or value.get("__type__") != "decimal"
                or set(value) != {"__type__", "value"}
                or type(value.get("value")) is not str
            ):
                raise GroundTruthPreparationError(f"{case_id} monetary values are not tagged Decimals.")
            try:
                decimal_value = Decimal(value["value"])
            except (InvalidOperation, ValueError, TypeError) as exc:
                raise GroundTruthPreparationError(f"{case_id} monetary value is invalid.") from exc
            if not decimal_value.is_finite() or decimal_value.as_tuple().exponent != -4:
                raise GroundTruthPreparationError(f"{case_id} monetary precision is invalid.")
        else:
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise GroundTruthPreparationError("AW2025-005 order counts are invalid.")
            total_order_count += value
            if value == 0:
                zero_ids.add(customer_id)
    return {"customer_ids": ids, "zero_order_ids": zero_ids, "total_order_count": total_order_count}


def _validate_capture(
    capture: dict[str, Any],
    selected_ids: tuple[str, ...],
) -> dict[str, dict[str, Any]]:
    if capture.get("capture_schema_version") != CAPTURE_SCHEMA_VERSION:
        raise GroundTruthPreparationError("Unsupported capture schema version.")
    if not isinstance(capture.get("captured_at_utc"), str):
        raise GroundTruthPreparationError("Capture timestamp is missing.")
    try:
        datetime.fromisoformat(capture["captured_at_utc"])
    except ValueError as exc:
        raise GroundTruthPreparationError("Capture timestamp is invalid.") from exc

    database = capture.get("database")
    if not isinstance(database, dict):
        raise GroundTruthPreparationError("Capture database provenance is missing.")
    if database.get("database_name") != EXPECTED_DATABASE:
        raise GroundTruthPreparationError("Capture database is not AdventureWorks2025.")
    if not isinstance(database.get("sql_server_version"), str) or not database["sql_server_version"]:
        raise GroundTruthPreparationError("SQL Server version is missing.")
    diagnostic_evidence = _validate_diagnostic_evidence(capture, selected_ids)

    cases = capture.get("cases")
    if not isinstance(cases, list):
        raise GroundTruthPreparationError("Capture cases are missing.")
    ids = [case.get("case_id") for case in cases if isinstance(case, dict)]
    if len(ids) != len(cases) or len(set(ids)) != len(ids):
        raise GroundTruthPreparationError("Capture case IDs must be unique.")
    if set(ids) != set(selected_ids):
        raise GroundTruthPreparationError(
            "Capture contains unexpected or missing selected cases."
        )

    validated = {}
    large_observations: dict[str, dict[str, Any]] = {}
    for case in cases:
        case_id = case["case_id"]
        registered = _registered_case(case_id)
        if case.get("question") != registered["question"]:
            raise GroundTruthPreparationError(f"Question mismatch for {case_id}.")
        if case.get("reference_sql", "").strip() != registered["sql"].strip():
            raise GroundTruthPreparationError(f"Reference SQL mismatch for {case_id}.")
        result = case.get("captured_result")
        if not isinstance(result, dict):
            raise GroundTruthPreparationError(f"Result is missing for {case_id}.")
        if result.get("truncated") is not False:
            raise GroundTruthPreparationError(f"Result is truncated for {case_id}.")
        columns = result.get("columns")
        rows = result.get("rows")
        if columns != registered.get("expected_columns") and case_id in PILOT_COLUMNS:
            expected_columns = PILOT_COLUMNS[case_id]
        else:
            expected_columns = registered.get("expected_columns")
        if columns != expected_columns or not isinstance(rows, list):
            raise GroundTruthPreparationError(f"Output columns or rows are invalid for {case_id}.")
        if result.get("row_count") != len(rows):
            raise GroundTruthPreparationError(f"Row count mismatch for {case_id}.")
        if case_id in LARGE_CARDINALITY_CASE_IDS:
            assert diagnostic_evidence is not None
            expected_large_count = diagnostic_evidence["expected_reference_cardinalities"][case_id]
            large_observations[case_id] = _validate_large_result(
                case_id, result, expected_large_count
            )
        expected_row_count = registered.get("expected_row_count")
        if expected_row_count is None:
            expected_row_count = PILOT_ROW_COUNTS.get(case_id)
        if expected_row_count is not None and len(rows) != expected_row_count:
            if case_id == "AW2025-010":
                raise GroundTruthPreparationError(
                    "AW2025-010 must return exactly one aggregate row."
                )
            raise GroundTruthPreparationError(
                f"Unexpected row count for {case_id}; expected "
                f"exactly {expected_row_count}."
            )
        if registered.get("top_n") is not None and result.get("top_n_complete") is not True:
            raise GroundTruthPreparationError(f"{case_id} TOP result is incomplete.")
        for row in rows:
            if not isinstance(row, list) or len(row) != len(columns):
                raise GroundTruthPreparationError(f"Malformed row for {case_id}.")
            for value in row:
                _validate_tagged_value(value)
        validated[case_id] = case
    if diagnostic_evidence is not None:
        expected = diagnostic_evidence["expected_reference_cardinalities"]
        if {"AW2025-002", "AW2025-003"}.issubset(large_observations):
            if large_observations["AW2025-002"]["customer_ids"] != large_observations["AW2025-003"]["customer_ids"]:
                raise GroundTruthPreparationError("Large-case CustomerID sets disagree.")
        if "AW2025-005" in large_observations:
            five = large_observations["AW2025-005"]
            if len(five["zero_order_ids"]) != diagnostic_evidence["customers_with_zero_orders"]:
                raise GroundTruthPreparationError("AW2025-005 zero-order population is incomplete.")
            if five["total_order_count"] != diagnostic_evidence["sales_order_count"]:
                raise GroundTruthPreparationError("AW2025-005 total order count is contradictory.")
            positive_ids = five["customer_ids"] - five["zero_order_ids"]
            for case_id in ("AW2025-002", "AW2025-003"):
                if case_id in large_observations and large_observations[case_id]["customer_ids"] != positive_ids:
                    raise GroundTruthPreparationError("Represented customer IDs disagree with AW2025-005.")
    return validated


def _case_expectation(case: dict[str, Any]) -> dict[str, Any]:
    case_id = case["case_id"]
    result = case["captured_result"]
    registered = _registered_case(case_id)
    required = registered.get("required_sql_invariants")
    if required is None:
        required = (
            ["table:Production.Product"]
            if case_id == "AW2025-004"
            else [
                "table:Sales.Customer",
                "table:Sales.SalesOrderHeader",
                "aggregate:COUNT",
            ]
        )
    updated = deepcopy(case)
    updated.pop("captured_result", None)
    updated["reference_sql"] = case["reference_sql"]
    updated["expected_columns"] = result["columns"]
    updated["required_sql_invariants"] = required
    updated["forbidden_sql_invariants"] = registered.get("forbidden_sql_invariants", [])
    updated["expected_rows"] = result["rows"]
    updated["expected_row_count"] = result["row_count"]
    updated["order_sensitive"] = registered.get("order_sensitive", case_id == "AW2025-004")
    updated["numeric_tolerance"] = registered.get("numeric_tolerance")
    updated["review_status"] = "review_required"
    definition = registered.get("business_definition")
    updated["review_notes"] = (
        "Proposed from captured reference evidence; remains review_required until "
        "business and database review authorizes promotion. "
        + (definition or case.get("ordering_policy", ""))
    )
    return updated


def prepare_proposal(
    capture_path: Path,
    dataset_path: Path,
    output_dir: Path,
    *,
    case_ids: tuple[str, ...] | list[str] | None = None,
) -> Path:
    """Create a review-only proposal without modifying the authoritative dataset."""

    try:
        selected_ids = tuple(case["case_id"] for case in select_reference_cases(case_ids))
    except GroundTruthCaptureError as exc:
        raise GroundTruthPreparationError(str(exc)) from exc
    capture = _load_json(capture_path)
    validated = _validate_capture(capture, selected_ids)
    dataset = _load_json(dataset_path)
    if dataset.get("schema_version") != 1 or dataset.get("dataset_id") != "adventureworks2025-semantic-v1":
        raise GroundTruthPreparationError("Unsupported semantic dataset identity or version.")
    cases = dataset.get("cases")
    if not isinstance(cases, list) or len(cases) != 14:
        raise GroundTruthPreparationError("Authoritative dataset must contain 14 cases.")

    pilot_ids = set(PILOT_IDS)
    for case in cases:
        if (
            case.get("case_id") in selected_ids
            and case.get("review_status") == "verified"
            and case.get("case_id") not in pilot_ids
        ):
            raise GroundTruthPreparationError(
                "Refusing to replace already-verified case "
                f"{case['case_id']}; only the established pilot workflow may "
                "produce a review proposal for a verified case."
            )

    proposal_cases = []
    for case in cases:
        if case["case_id"] in validated:
            proposal_cases.append(_case_expectation(validated[case["case_id"]]))
        else:
            proposal_cases.append(deepcopy(case))

    proposal = {
        "proposal_schema_version": PROPOSAL_SCHEMA_VERSION,
        "source_capture": {
            "file_name": capture_path.name,
            "capture_schema_version": capture["capture_schema_version"],
            "captured_at_utc": capture["captured_at_utc"],
            "database_name": capture["database"]["database_name"],
            "sql_server_version": capture["database"]["sql_server_version"],
        },
        "dataset": {
            "schema_version": dataset["schema_version"],
            "dataset_id": dataset["dataset_id"],
            "cases": proposal_cases,
        },
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f"semantic_ground_truth_proposal_{capture_path.stem}.json"
    output_path.write_text(json.dumps(proposal, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return output_path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capture_path", type=Path)
    parser.add_argument("--dataset-path", type=Path, default=Path("evaluation/semantic_cases.json"))
    parser.add_argument("--output-dir", type=Path, default=Path("reports/semantic_ground_truth/proposals"))
    parser.add_argument("--case-id", action="append", dest="case_ids")
    args = parser.parse_args()
    try:
        path = prepare_proposal(
            args.capture_path,
            args.dataset_path,
            args.output_dir,
            case_ids=args.case_ids,
        )
    except GroundTruthPreparationError as exc:
        print(f"Ground-truth proposal rejected: {exc}")
        return 1
    print(f"Ground-truth proposal written to: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
