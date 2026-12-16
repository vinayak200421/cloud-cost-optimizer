"""Tests for synthetic billing generation."""

from __future__ import annotations

import copy
from collections import defaultdict
import json
import os
from pathlib import Path
from unittest.mock import patch

import pytest

from billing_generator import BillingValidationError, generate_billing, validate_billing
from categories import categorize
from schemas import BILLING_SCHEMA
from jsonschema import validate


PROFILE = {
    "name": "E-commerce Market Analysis Tool",
    "budget_inr_per_month": 3000,
    "description": "Tracks monthly top-selling e-commerce products.",
    "tech_stack": {
        "frontend": "React",
        "backend": "Node.js",
        "database": "MongoDB",
        "hosting": "AWS",
    },
    "non_functional_requirements": ["cost efficiency"],
}

SERVICES = [
    "EC2", "Lambda", "RDS", "MongoDB", "S3", "Blob Storage",
    "CloudFront", "Load Balancer", "CloudWatch", "Prometheus",
    "Lambda", "Route 53",
]


def valid_records() -> list[dict]:
    records = []
    for index, service in enumerate(SERVICES, start=1):
        records.append({
            "month": "2026-12",
            "service": service,
            "resource_id": f"resource-{index}",
            "region": "ap-south-1",
            "usage_type": "monthly usage",
            "usage_quantity": 1,
            "unit": "unit",
            "cost_inr": 250,
            "desc": f"Synthetic cost for {service}",
        })
    return records


def write_profile(tmp_path: Path) -> Path:
    profile_path = tmp_path / "project_profile.json"
    profile_path.write_text(json.dumps(PROFILE, ensure_ascii=False), encoding="utf-8")
    return profile_path


def test_count_too_low() -> None:
    records = valid_records()[:11]
    assert any("record count" in error for error in validate_billing(records, 3000))


def test_count_too_high() -> None:
    records = valid_records()
    records.extend(copy.deepcopy(valid_records()[0:9]))
    assert any("record count" in error for error in validate_billing(records, 3000))


def test_missing_category() -> None:
    records = valid_records()
    records[2]["service"] = "Unknown custom service"
    records[3]["service"] = "Another unknown service"
    assert any("database" in error for error in validate_billing(records, 3000))


def test_budget_out_of_range() -> None:
    records = valid_records()
    for record in records:
        record["cost_inr"] = 100
    assert any("outside" in error for error in validate_billing(records, 3000))


def test_budget_is_checked_separately_for_each_month() -> None:
    records = valid_records()
    for index, record in enumerate(records):
        record["month"] = "2026-11" if index < 6 else "2026-12"
        record["cost_inr"] = 500

    assert validate_billing(records, 3000) == []


def test_rejects_more_than_two_months() -> None:
    records = valid_records()
    for index, record in enumerate(records):
        record["month"] = f"2026-{index + 1:02d}"

    assert any("one or two months" in error for error in validate_billing(records, 3000))


@pytest.mark.parametrize(
    ("service", "expected"),
    [
        ("Compute Engine", "compute"),
        ("Cloud SQL", "database"),
        ("Azure Monitor", "monitoring"),
        ("Cloud Storage", "storage"),
        ("Nginx", "networking"),
        ("AWS Direct Connect", "networking"),
    ],
)
def test_common_service_names_are_categorized(service: str, expected: str) -> None:
    assert categorize(service) == expected


def test_schema_accepts_small_positive_fractional_cost() -> None:
    record = valid_records()[0]
    record["cost_inr"] = 0.5

    validate(instance={"records": [record]}, schema=BILLING_SCHEMA)
    assert record["cost_inr"] > 0


def test_retry_succeeds(tmp_path: Path) -> None:
    profile_path = write_profile(tmp_path)
    output_path = tmp_path / "mock_billing.json"
    low_budget_records = copy.deepcopy(valid_records())
    for record in low_budget_records:
        record["cost_inr"] = 100

    with patch(
        "billing_generator.call_llm_json",
        side_effect=[{"records": low_budget_records}, {"records": valid_records()}],
    ) as mock_llm:
        result = generate_billing(profile_path, output_path)

    assert len(result) == 12
    assert mock_llm.call_count == 2
    assert all(call.kwargs["max_tokens"] == 3500 for call in mock_llm.call_args_list)
    assert json.loads(output_path.read_text(encoding="utf-8")) == result


def test_retry_fails(tmp_path: Path) -> None:
    profile_path = write_profile(tmp_path)
    output_path = tmp_path / "mock_billing.json"
    low_budget_records = copy.deepcopy(valid_records())
    for record in low_budget_records:
        record["cost_inr"] = 100

    with patch(
        "billing_generator.call_llm_json",
        side_effect=[
            {"records": low_budget_records},
            {"records": low_budget_records},
            {"records": low_budget_records},
        ],
    ):
        with pytest.raises(BillingValidationError, match="after two correction retries"):
            generate_billing(profile_path, output_path)


def test_two_count_corrections_then_sixteen_records_succeed(tmp_path: Path) -> None:
    profile_path = write_profile(tmp_path)
    output_path = tmp_path / "mock_billing.json"
    eleven_records = valid_records()[:11]
    sixteen_records = copy.deepcopy(valid_records())
    for index in range(4):
        additional = copy.deepcopy(valid_records()[index])
        additional["resource_id"] = f"additional-{index}"
        additional["cost_inr"] = 50
        sixteen_records.append(additional)

    with patch(
        "billing_generator.call_llm_json",
        side_effect=[
            {"records": eleven_records},
            {"records": eleven_records},
            {"records": sixteen_records},
        ],
    ) as mock_llm:
        generated = generate_billing(profile_path, output_path)

    assert len(generated) == 16
    assert mock_llm.call_count == 3
    for retry_call in mock_llm.call_args_list[1:]:
        prompt = retry_call.kwargs["user_prompt"]
        assert "record count must be 12-20; received 11" in prompt
        assert "previous response contained 11 records" in prompt
        assert "exact target is 16 records" in prompt


def test_all_three_eleven_record_responses_fail(tmp_path: Path) -> None:
    profile_path = write_profile(tmp_path)
    output_path = tmp_path / "mock_billing.json"
    eleven_records = valid_records()[:11]

    with patch(
        "billing_generator.call_llm_json",
        side_effect=[
            {"records": eleven_records},
            {"records": eleven_records},
            {"records": eleven_records},
        ],
    ) as mock_llm:
        with pytest.raises(BillingValidationError, match="after two correction retries"):
            generate_billing(profile_path, output_path)

    assert mock_llm.call_count == 3


def test_output_file_is_plain_array(tmp_path: Path) -> None:
    profile_path = write_profile(tmp_path)
    output_path = tmp_path / "mock_billing.json"
    records = valid_records()
    records[0]["cost_inr"] = 0.5
    records[1]["cost_inr"] = 499.495
    records[2]["cost_inr"] = 250.567

    with patch("billing_generator.call_llm_json", return_value={"records": records}):
        result = generate_billing(profile_path, output_path)

    raw = json.loads(output_path.read_text(encoding="utf-8"))
    assert isinstance(raw, list)
    assert raw == result
    assert len(raw) == 12
    assert all(
        set(record)
        == {
            "month", "service", "resource_id", "region", "usage_type",
            "usage_quantity", "unit", "cost_inr", "desc",
        }
        for record in raw
    )
    assert all(record["cost_inr"] == round(record["cost_inr"], 2) for record in raw)
    assert raw[0]["cost_inr"] == 0.5
    assert raw[1]["cost_inr"] == 499.5
    assert raw[2]["cost_inr"] == 250.57
    assert all(record["service"] != "Service 1" for record in raw)
    assert all(record["desc"].strip() for record in raw)


def test_failed_run_preserves_existing_output(tmp_path: Path) -> None:
    profile_path = write_profile(tmp_path)
    output_path = tmp_path / "mock_billing.json"
    original = '[{"known":"good"}]\n'
    output_path.write_text(original, encoding="utf-8")

    low_budget_records = copy.deepcopy(valid_records())
    for record in low_budget_records:
        record["cost_inr"] = 100

    with patch(
        "billing_generator.call_llm_json",
        side_effect=[
            {"records": low_budget_records},
            {"records": low_budget_records},
            {"records": low_budget_records},
        ],
    ):
        with pytest.raises(BillingValidationError):
            generate_billing(profile_path, output_path)

    assert output_path.read_text(encoding="utf-8") == original
    assert not list(tmp_path.glob("*.tmp"))
    assert not list(tmp_path.glob(".*.tmp"))


@pytest.mark.integration
def test_real_billing_example(tmp_path: Path) -> None:
    """Call Groq once to verify the billing object contract and validation."""
    from dotenv import load_dotenv

    load_dotenv()
    pytest.importorskip("groq")
    if not os.getenv("GROQ_API_KEY"):
        pytest.skip("GROQ_API_KEY is not set")

    profile_path = write_profile(tmp_path)
    output_path = tmp_path / "mock_billing.json"

    records = generate_billing(profile_path, output_path)
    raw = json.loads(output_path.read_text(encoding="utf-8"))
    expected_fields = {
        "month", "service", "resource_id", "region", "usage_type",
        "usage_quantity", "unit", "cost_inr", "desc",
    }
    monthly_totals: dict[str, float] = defaultdict(float)

    assert isinstance(raw, list)
    assert 12 <= len(raw) <= 20
    assert all(set(record) == expected_fields for record in raw)
    assert len({record["month"] for record in raw}) <= 2
    for record in raw:
        monthly_totals[record["month"]] += record["cost_inr"]
        assert record["service"].strip()
        assert record["service"].lower() != "service 1"
        assert record["desc"].strip()
        assert record["cost_inr"] > 0
        assert record["cost_inr"] == round(record["cost_inr"], 2)
        assert categorize(record["service"]) != "other"

    assert all(2100 <= total <= 3900 for total in monthly_totals.values())
    assert raw == records
