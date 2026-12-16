"""Tests for the self-contained HTML report exporter."""

from __future__ import annotations

import json
from pathlib import Path

from report_html import export_html


def make_report() -> dict:
    def recommendation(title: str, savings: float) -> dict:
        return {
            "title": title,
            "service": "EC2",
            "current_cost": 1000,
            "potential_savings": savings,
            "recommendation_type": "right_sizing",
            "description": "Resize to match actual usage.",
            "implementation_effort": "medium",
            "risk_level": "low",
            "steps": ["Review usage", "Resize instance"],
            "cloud_providers": ["AWS", "Azure"],
        }

    return {
        "project_name": "Example Cloud Project",
        "analysis": {
            "analysis_month": "2026-01",
            "total_monthly_cost": 2500.5,
            "budget": 3000,
            "budget_variance": -499.5,
            "service_costs": {"EC2": 1800.5, "S3": 700},
            "high_cost_services": ["EC2"],
            "is_over_budget": False,
        },
        "recommendations": [
            recommendation("Smaller recommendation", 10),
            recommendation("Largest recommendation", 100),
        ],
        "summary": {
            "total_potential_savings": 110,
            "savings_percentage": 4.4,
            "recommendations_count": 2,
            "high_impact_recommendations": 2,
        },
    }


def write_report(tmp_path: Path, report: dict) -> Path:
    report_path = tmp_path / "cost_optimization_report.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False), encoding="utf-8")
    return report_path


def test_html_contains_project_totals_and_sorted_cards(tmp_path: Path) -> None:
    report_path = write_report(tmp_path, make_report())
    output_path = tmp_path / "report.html"

    export_html(report_path, output_path)

    content = output_path.read_text(encoding="utf-8")
    assert "Example Cloud Project" in content
    assert "INR 2,500.50" in content
    assert "INR 3,000.00" in content
    assert "INR -499.50" in content
    assert "Over budget" not in content
    assert "Under budget" in content
    assert "EC2" in content and "S3" in content
    assert content.index("Largest recommendation") < content.index("Smaller recommendation")
    assert "Potential savings: INR 100.00" in content
    assert 'class="badge type right_sizing">right sizing</b>' in content
    assert "Effort" in content and "Risk" in content
    assert "High-impact recommendations" in content
    assert "<strong>2</strong>" in content
    assert "AWS" in content and "Azure" in content
    assert "<ol>" in content and "<li>Review usage</li>" in content
    assert "<style>" in content
    assert "https://" not in content and "http://" not in content


def test_html_escapes_all_untrusted_text(tmp_path: Path) -> None:
    report = make_report()
    report["project_name"] = "<script>alert('project')</script>"
    report["analysis"]["service_costs"] = {"<img src=x onerror=alert(1)>": 2500.5}
    report["analysis"]["high_cost_services"] = ["<b>service</b>"]
    report["recommendations"][0]["title"] = "<script>alert('title')</script>"
    report["recommendations"][0]["description"] = "<script>alert('description')</script>"
    report["recommendations"][0]["recommendation_type"] = "<script>type</script>"
    report["recommendations"][0]["steps"] = ["<img src=x>", "Safe step"]
    report["recommendations"][0]["cloud_providers"] = ["<svg onload=alert(1)>"]
    report_path = write_report(tmp_path, report)
    output_path = tmp_path / "escaped.html"

    export_html(report_path, output_path)

    content = output_path.read_text(encoding="utf-8")
    assert "&lt;script&gt;alert(&#x27;project&#x27;)&lt;/script&gt;" in content
    assert "&lt;img src=x onerror=alert(1)&gt;" in content
    assert "&lt;script&gt;alert(&#x27;title&#x27;)&lt;/script&gt;" in content
    assert "&lt;script&gt;alert(&#x27;description&#x27;)&lt;/script&gt;" in content
    assert "&lt;script&gt;type&lt;/script&gt;" in content
    assert "&lt;svg onload=alert(1)&gt;" in content
    assert "<script>alert('project')</script>" not in content
    assert "<img src=x onerror=alert(1)>" not in content
    assert 'class="badge type unknown"' in content


def test_html_handles_zero_recommendations(tmp_path: Path) -> None:
    report = make_report()
    report["recommendations"] = []
    report["summary"].update(
        total_potential_savings=0,
        savings_percentage=0,
        recommendations_count=0,
    )
    report_path = write_report(tmp_path, report)
    output_path = tmp_path / "empty-recommendations.html"

    export_html(report_path, output_path)

    content = output_path.read_text(encoding="utf-8")
    assert "No recommendations available." in content
    assert "INR 0.00" in content
    assert output_path.is_file()


def test_html_handles_zero_budget_without_dividing_by_zero(tmp_path: Path) -> None:
    report = make_report()
    report["analysis"]["budget"] = 0
    report["analysis"]["is_over_budget"] = True
    report_path = write_report(tmp_path, report)
    output_path = tmp_path / "zero-budget.html"

    export_html(report_path, output_path)

    content = output_path.read_text(encoding="utf-8")
    assert "width: 0.00%" in content
    assert "Over budget" in content
