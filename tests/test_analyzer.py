"""Tests for Python cost analysis and LLM recommendations."""

from __future__ import annotations

import json
import os
from pathlib import Path
from unittest.mock import patch

import pytest
from jsonschema import validate

from analyzer import AnalysisError, analyze
from schemas import REPORT_SCHEMA


PROFILE = {
    "name": "Test Cloud Project",
    "budget_inr_per_month": 2000,
    "description": "A small service used to test cost analysis.",
    "tech_stack": {"backend": "Python", "database": "PostgreSQL"},
    "non_functional_requirements": [],
}


def billing_records() -> list[dict]:
    return [
        {
            "month": "2026-01",
            "service": "EC2",
            "resource_id": "old-instance",
            "region": "ap-south-1",
            "usage_type": "compute hours",
            "usage_quantity": 100,
            "unit": "hours",
            "cost_inr": 9000,
            "desc": "Previous month compute",
        },
        {
            "month": "2026-02",
            "service": "EC2",
            "resource_id": "instance-1",
            "region": "ap-south-1",
            "usage_type": "compute hours",
            "usage_quantity": 100,
            "unit": "hours",
            "cost_inr": 1000,
            "desc": "Current month compute",
        },
        {
            "month": "2026-02",
            "service": "S3",
            "resource_id": "bucket-1",
            "region": "ap-south-1",
            "usage_type": "storage",
            "usage_quantity": 100,
            "unit": "GB-month",
            "cost_inr": 500,
            "desc": "Current month object storage",
        },
    ]


def recommendations(
    *,
    count: int = 6,
    has_alternative: bool = True,
    savings: float = 200,
    service: str = "EC2",
) -> dict:
    items = []
    for index in range(count):
        items.append({
            "title": f"Recommendation {index + 1}",
            "service": service,
            "current_cost": 9999,
            "potential_savings": savings,
            "recommendation_type": (
                "free_tier" if index == 0 and has_alternative else "right_sizing"
            ),
            "description": "Reduce ongoing resource costs while retaining required capacity.",
            "implementation_effort": "medium",
            "risk_level": "low",
            "steps": ["Review usage", "Apply the change"],
            "cloud_providers": ["AWS", "Azure", "GCP", "Open Source"],
        })
    return {"recommendations": items}


def write_inputs(tmp_path: Path, *, budget: float | None = None) -> tuple[Path, Path, Path]:
    profile_path = tmp_path / "project_profile.json"
    billing_path = tmp_path / "mock_billing.json"
    output_path = tmp_path / "cost_optimization_report.json"

    profile = dict(PROFILE)
    if budget is not None:
        profile["budget_inr_per_month"] = budget
    profile_path.write_text(json.dumps(profile), encoding="utf-8")
    billing_path.write_text(json.dumps(billing_records()), encoding="utf-8")
    return profile_path, billing_path, output_path


def run_with_recommendations(
    tmp_path: Path,
    response: dict,
    *,
    budget: float | None = None,
) -> dict:
    profile_path, billing_path, output_path = write_inputs(tmp_path, budget=budget)
    with patch("analyzer.call_llm_json", return_value=response):
        return analyze(profile_path, billing_path, output_path)


def test_cost_math_uses_latest_month_and_under_budget_flag(tmp_path: Path) -> None:
    report = run_with_recommendations(tmp_path, recommendations())

    assert report["analysis"]["analysis_month"] == "2026-02"
    assert report["analysis"]["total_monthly_cost"] == 1500
    assert report["analysis"]["budget"] == 2000
    assert report["analysis"]["budget_variance"] == -500
    assert report["analysis"]["service_costs"] == {"EC2": 1000, "S3": 500}
    assert report["analysis"]["is_over_budget"] is False


def test_over_budget_flag_and_top_three_cost_services(tmp_path: Path) -> None:
    report = run_with_recommendations(tmp_path, recommendations(), budget=1000)

    assert report["analysis"]["is_over_budget"] is True
    assert report["analysis"]["budget_variance"] == 500
    assert set(report["analysis"]["high_cost_services"]) == {"EC2", "S3"}


def test_savings_are_clamped_scaled_and_summarized(tmp_path: Path) -> None:
    report = run_with_recommendations(tmp_path, recommendations(savings=2000))

    normalized = report["recommendations"]
    assert all(item["current_cost"] == 1000 for item in normalized)
    assert all(item["potential_savings"] == 250 for item in normalized)
    assert report["summary"]["total_potential_savings"] == 1500
    assert report["summary"]["savings_percentage"] == 100.0
    assert report["summary"]["recommendations_count"] == 6
    assert len(report["summary"]["high_impact_recommendations"]) == 6


def test_service_matching_for_current_cost_is_case_insensitive(tmp_path: Path) -> None:
    report = run_with_recommendations(tmp_path, recommendations(service="eC2"))

    assert all(item["current_cost"] == 1000 for item in report["recommendations"])


def test_invalid_recommendation_count_retries(tmp_path: Path) -> None:
    profile_path, billing_path, output_path = write_inputs(tmp_path)
    with patch(
        "analyzer.call_llm_json",
        side_effect=[recommendations(count=5), recommendations()],
    ) as mock_llm:
        report = analyze(profile_path, billing_path, output_path)

    assert mock_llm.call_count == 2
    assert len(report["recommendations"]) == 6


def test_missing_open_source_alternative_retries(tmp_path: Path) -> None:
    profile_path, billing_path, output_path = write_inputs(tmp_path)
    with patch(
        "analyzer.call_llm_json",
        side_effect=[recommendations(has_alternative=False), recommendations()],
    ) as mock_llm:
        analyze(profile_path, billing_path, output_path)

    assert mock_llm.call_count == 2
    assert "Correction required" in mock_llm.call_args_list[1].kwargs["user_prompt"]


def test_missing_cloud_provider_target_retries(tmp_path: Path) -> None:
    profile_path, billing_path, output_path = write_inputs(tmp_path)
    missing_gcp = recommendations()
    for item in missing_gcp["recommendations"]:
        item["cloud_providers"] = ["AWS", "Azure"]

    with patch(
        "analyzer.call_llm_json",
        side_effect=[missing_gcp, recommendations()],
    ) as mock_llm:
        analyze(profile_path, billing_path, output_path)

    assert mock_llm.call_count == 2
    assert "targeting GCP" in mock_llm.call_args_list[1].kwargs["user_prompt"]


def test_unsupported_numeric_recommendation_claims_trigger_retry(tmp_path: Path) -> None:
    profile_path, billing_path, output_path = write_inputs(tmp_path)
    unsupported = recommendations()
    unsupported["recommendations"][0]["description"] += (
        " Switch after 1-year and reduce costs by 20% using 80 hours of usage."
    )

    with patch(
        "analyzer.call_llm_json",
        side_effect=[unsupported, recommendations()],
    ) as mock_llm:
        analyze(profile_path, billing_path, output_path)

    assert mock_llm.call_count == 2
    correction_prompt = mock_llm.call_args_list[1].kwargs["user_prompt"]
    assert "80 hours" in correction_prompt
    assert "1 year" in correction_prompt
    assert "20 %" in correction_prompt


def test_missing_open_source_alternative_after_retry_fails(tmp_path: Path) -> None:
    profile_path, billing_path, output_path = write_inputs(tmp_path)
    invalid = recommendations(has_alternative=False)
    with patch("analyzer.call_llm_json", side_effect=[invalid, invalid]):
        with pytest.raises(AnalysisError, match="after one retry"):
            analyze(profile_path, billing_path, output_path)


def test_recommendation_count_fails_after_retry(tmp_path: Path) -> None:
    profile_path, billing_path, output_path = write_inputs(tmp_path)
    invalid = recommendations(count=5)
    with patch("analyzer.call_llm_json", side_effect=[invalid, invalid]):
        with pytest.raises(AnalysisError, match="after one retry"):
            analyze(profile_path, billing_path, output_path)


def test_report_is_schema_valid_and_written_atomically(tmp_path: Path) -> None:
    profile_path, billing_path, output_path = write_inputs(tmp_path)
    with patch("analyzer.call_llm_json", return_value=recommendations()):
        report = analyze(profile_path, billing_path, output_path)

    validate(instance=report, schema=REPORT_SCHEMA)
    saved = json.loads(output_path.read_text(encoding="utf-8"))
    assert saved == report
    assert not list(tmp_path.glob(".*.tmp"))


@pytest.mark.integration
def test_live_recommendation_generation(tmp_path: Path) -> None:
    """Verify live Groq output conforms to the recommendation/report contract."""
    from dotenv import load_dotenv

    load_dotenv()
    pytest.importorskip("groq")
    if not os.getenv("GROQ_API_KEY"):
        pytest.skip("GROQ_API_KEY is not set")

    profile_path, billing_path, output_path = write_inputs(tmp_path)
    report = analyze(profile_path, billing_path, output_path)

    validate(instance=report, schema=REPORT_SCHEMA)
    assert 6 <= report["summary"]["recommendations_count"] <= 10
    assert report["analysis"]["analysis_month"] == "2026-02"
