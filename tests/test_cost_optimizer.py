"""Tests for the menu-driven CLI actions."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import patch

import cost_optimizer
from llm_client import LLMResponseError
from profile_extractor import NO_MONTHLY_BUDGET_MESSAGE


def patch_paths(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setattr(cost_optimizer, "PROJECT_DESCRIPTION_PATH", tmp_path / "project_description.txt")
    monkeypatch.setattr(cost_optimizer, "PROJECT_PROFILE_PATH", tmp_path / "project_profile.json")
    monkeypatch.setattr(cost_optimizer, "MOCK_BILLING_PATH", tmp_path / "mock_billing.json")
    monkeypatch.setattr(cost_optimizer, "REPORT_PATH", tmp_path / "cost_optimization_report.json")
    monkeypatch.setattr(cost_optimizer, "OUTPUT_DIRECTORY", tmp_path / "output")


def sample_report() -> dict:
    return {
        "project_name": "Example App",
        "analysis": {
            "analysis_month": "2026-01",
            "total_monthly_cost": 2750,
            "budget": 3000,
            "budget_variance": -250,
            "service_costs": {"EC2": 2750},
            "high_cost_services": ["EC2"],
            "is_over_budget": False,
        },
        "recommendations": [
            {
                "title": "Use a smaller instance",
                "service": "EC2",
                "current_cost": 2750,
                "potential_savings": 500,
                "recommendation_type": "right_sizing",
                "description": "Match the instance size to observed usage.",
                "implementation_effort": "low",
                "risk_level": "low",
                "steps": ["Review usage", "Resize the instance"],
                "cloud_providers": ["AWS", "Azure"],
            }
        ],
        "summary": {
            "total_potential_savings": 500,
            "savings_percentage": 18.18,
            "recommendations_count": 1,
            "high_impact_recommendations": 0,
        },
    }


def test_enter_description_saves_and_prints_extracted_profile(
    monkeypatch,
    tmp_path: Path,
    capsys,
) -> None:
    patch_paths(monkeypatch, tmp_path)
    inputs = iter(["Build a service", "Use Python and Postgres", ""])
    monkeypatch.setattr("builtins.input", lambda *args: next(inputs))
    profile = {
        "name": "Example App",
        "budget_inr_per_month": 3000,
        "tech_stack": {"backend": "Python", "database": "PostgreSQL"},
    }

    with patch("cost_optimizer.extract_profile", return_value=profile) as mock_extract:
        cost_optimizer.enter_new_project_description()

    assert cost_optimizer.PROJECT_DESCRIPTION_PATH.read_text(encoding="utf-8") == (
        "Build a service\nUse Python and Postgres\n"
    )
    mock_extract.assert_called_once_with(
        cost_optimizer.PROJECT_DESCRIPTION_PATH,
        cost_optimizer.PROJECT_PROFILE_PATH,
    )
    output = capsys.readouterr().out
    assert "Example App" in output
    assert "INR 3,000.00" in output
    assert "backend: Python" in output
    assert "database: PostgreSQL" in output


def test_empty_description_is_rejected(monkeypatch, tmp_path: Path, capsys) -> None:
    patch_paths(monkeypatch, tmp_path)
    inputs = iter(["  ", ""])
    monkeypatch.setattr("builtins.input", lambda *args: next(inputs))

    with patch("cost_optimizer.extract_profile") as mock_extract:
        cost_optimizer.enter_new_project_description()

    assert not cost_optimizer.PROJECT_DESCRIPTION_PATH.exists()
    mock_extract.assert_not_called()
    assert "Description is empty" in capsys.readouterr().out


def test_missing_budget_message_prompts_for_description_again(
    monkeypatch,
    tmp_path: Path,
    capsys,
) -> None:
    patch_paths(monkeypatch, tmp_path)
    inputs = iter(["No budget mentioned", "", "Budget is 5000", ""])
    monkeypatch.setattr("builtins.input", lambda *args: next(inputs))
    profile = {
        "name": "Example App",
        "budget_inr_per_month": 5000,
        "tech_stack": {},
    }

    with patch(
        "cost_optimizer.extract_profile",
        side_effect=[ValueError(NO_MONTHLY_BUDGET_MESSAGE), profile],
    ) as mock_extract:
        cost_optimizer.enter_new_project_description()

    assert mock_extract.call_count == 2
    assert cost_optimizer.PROJECT_DESCRIPTION_PATH.read_text(encoding="utf-8") == "Budget is 5000\n"
    output = capsys.readouterr().out
    assert NO_MONTHLY_BUDGET_MESSAGE in output
    assert "Monthly budget: INR 5,000.00" in output


def test_analysis_without_profile_points_to_option_one(
    monkeypatch,
    tmp_path: Path,
    capsys,
) -> None:
    patch_paths(monkeypatch, tmp_path)

    cost_optimizer.run_complete_cost_analysis()

    assert "Choose option 1" in capsys.readouterr().out


def test_analysis_builds_missing_profile_from_existing_description(
    monkeypatch,
    tmp_path: Path,
    capsys,
) -> None:
    patch_paths(monkeypatch, tmp_path)
    cost_optimizer.PROJECT_DESCRIPTION_PATH.write_text("Existing description", encoding="utf-8")
    profile = {"name": "Example App", "budget_inr_per_month": 3000, "tech_stack": {}}

    def fake_extract(description_path, profile_path):
        profile_path.write_text(json.dumps(profile), encoding="utf-8")
        return profile

    with (
        patch("cost_optimizer.extract_profile", side_effect=fake_extract),
        patch("cost_optimizer.generate_billing") as mock_billing,
        patch("cost_optimizer.time.sleep") as mock_sleep,
        patch("cost_optimizer.analyze", return_value=sample_report()) as mock_analyze,
    ):
        cost_optimizer.run_complete_cost_analysis()

    mock_billing.assert_called_once_with(
        cost_optimizer.PROJECT_PROFILE_PATH,
        cost_optimizer.MOCK_BILLING_PATH,
    )
    mock_analyze.assert_called_once_with(
        cost_optimizer.PROJECT_PROFILE_PATH,
        cost_optimizer.MOCK_BILLING_PATH,
        cost_optimizer.REPORT_PATH,
    )
    mock_sleep.assert_called_once_with(5)
    output = capsys.readouterr().out
    assert "Generating synthetic billing" in output
    assert "Analyzing costs" in output
    assert "Total cost: INR 2,750.00" in output
    assert "Budget: INR 3,000.00" in output
    assert "Variance: INR -250.00" in output
    assert "UNDER BUDGET" in output


def test_analysis_headline_marks_over_budget(monkeypatch, tmp_path: Path, capsys) -> None:
    patch_paths(monkeypatch, tmp_path)
    cost_optimizer.PROJECT_PROFILE_PATH.write_text("{}", encoding="utf-8")
    over_budget_report = sample_report()
    over_budget_report["analysis"].update(
        total_monthly_cost=3500,
        budget_variance=500,
        is_over_budget=True,
    )

    with (
        patch("cost_optimizer.generate_billing"),
        patch("cost_optimizer.time.sleep"),
        patch("cost_optimizer.analyze", return_value=over_budget_report),
    ):
        cost_optimizer.run_complete_cost_analysis()

    assert "OVER BUDGET" in capsys.readouterr().out


def test_view_recommendations_without_report(monkeypatch, tmp_path: Path, capsys) -> None:
    patch_paths(monkeypatch, tmp_path)

    cost_optimizer.view_recommendations()

    assert "No cost report found" in capsys.readouterr().out


def test_view_recommendations_prints_details_and_summary(
    monkeypatch,
    tmp_path: Path,
    capsys,
) -> None:
    patch_paths(monkeypatch, tmp_path)
    cost_optimizer.REPORT_PATH.write_text(json.dumps(sample_report()), encoding="utf-8")

    cost_optimizer.view_recommendations()

    output = capsys.readouterr().out
    assert "Use a smaller instance" in output
    assert "Current cost: INR 2,750.00" in output
    assert "Potential savings: INR 500.00" in output
    assert "Effort: low" in output
    assert "Risk: low" in output
    assert "Providers: AWS, Azure" in output
    assert "Review usage" in output
    assert "Total potential savings: INR 500.00" in output
    assert "Savings percentage: 18.18%" in output


def test_export_copies_json_and_writes_html(
    monkeypatch,
    tmp_path: Path,
    capsys,
) -> None:
    patch_paths(monkeypatch, tmp_path)
    report_text = json.dumps(sample_report(), indent=2)
    cost_optimizer.REPORT_PATH.write_text(report_text, encoding="utf-8")

    cost_optimizer.export_report()

    exported = cost_optimizer.OUTPUT_DIRECTORY / cost_optimizer.REPORT_PATH.name
    exported_html = cost_optimizer.OUTPUT_DIRECTORY / "cost_optimization_report.html"
    assert exported.read_text(encoding="utf-8") == report_text
    assert exported_html.is_file()
    assert "Example App" in exported_html.read_text(encoding="utf-8")
    output = capsys.readouterr().out
    assert "JSON report exported" in output
    assert "HTML report exported" in output


def test_main_catches_llm_error_without_traceback(monkeypatch, capsys) -> None:
    inputs = iter(["1", "description", "", "5"])
    monkeypatch.setattr("builtins.input", lambda *args: next(inputs))
    with patch(
        "cost_optimizer.enter_new_project_description",
        side_effect=LLMResponseError("Groq rate limit reached"),
    ):
        cost_optimizer.main()

    output = capsys.readouterr().out
    assert "Error: Groq rate limit reached" in output
    assert "Traceback" not in output
    assert "Goodbye" in output


def test_main_handles_eof_and_keyboard_interrupt(monkeypatch, capsys) -> None:
    def raise_eof(*args):
        raise EOFError

    def raise_interrupt(*args):
        raise KeyboardInterrupt

    monkeypatch.setattr("builtins.input", raise_eof)
    cost_optimizer.main()
    assert "Input closed. Goodbye." in capsys.readouterr().out

    monkeypatch.setattr("builtins.input", raise_interrupt)
    cost_optimizer.main()
    assert "Interrupted. Goodbye." in capsys.readouterr().out
