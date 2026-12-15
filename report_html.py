"""Export cost optimization reports as self-contained, escaped HTML."""

from __future__ import annotations

import html
import json
import os
import tempfile
from pathlib import Path
from typing import Any


def _text(value: Any) -> str:
    """Convert a value to escaped HTML text, including quoted attribute text."""
    return html.escape(str(value), quote=True)


def _inr(value: Any) -> str:
    """Format a numeric report amount consistently as INR."""
    try:
        amount = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Report contains a non-numeric amount: {value!r}") from exc
    return f"INR {amount:,.2f}"


def _badge_class(value: Any) -> str:
    """Return a safe CSS class for a known effort or risk level."""
    normalized = str(value).strip().lower()
    return normalized if normalized in {"low", "medium", "high"} else "unknown"


def _recommendation_type_badge(value: Any) -> tuple[str, str]:
    """Return a safe CSS class and escaped label for a recommendation type."""
    normalized = str(value).strip().lower()
    allowed = {
        "open_source",
        "free_tier",
        "alternative_provider",
        "right_sizing",
        "reserved_instances",
        "optimization",
        "storage_tiering",
    }
    css_class = normalized if normalized in allowed else "unknown"
    label = _text(normalized.replace("_", " ") if normalized else "unknown")
    return css_class, label


def _render_recommendation(item: dict[str, Any], index: int) -> str:
    """Render one escaped recommendation card."""
    effort = _badge_class(item.get("implementation_effort", ""))
    risk = _badge_class(item.get("risk_level", ""))
    recommendation_type, type_label = _recommendation_type_badge(
        item.get("recommendation_type", "")
    )
    providers = "".join(
        f'<span class="provider">{_text(provider)}</span>'
        for provider in item.get("cloud_providers", [])
    )
    steps = "".join(f"<li>{_text(step)}</li>" for step in item.get("steps", []))
    return f"""<article class="recommendation">
  <div class="recommendation-heading"><span class="ordinal">{index:02d}</span><h3>{_text(item.get('title', 'Untitled recommendation'))}</h3></div>
    <p class="recommendation-service">{_text(item.get('service', ''))} | current cost {_inr(item.get('current_cost', 0))}</p>
  <p>{_text(item.get('description', ''))}</p>
  <div class="recommendation-meta"><strong class="saving">Potential savings: {_inr(item.get('potential_savings', 0))}</strong>
        <span>Type <b class="badge type {recommendation_type}">{type_label}</b></span>
    <span>Effort <b class="badge {effort}">{_text(item.get('implementation_effort', 'unknown'))}</b></span>
    <span>Risk <b class="badge {risk}">{_text(item.get('risk_level', 'unknown'))}</b></span>
  </div>
  <div class="providers">{providers}</div>
  <ol>{steps}</ol>
</article>"""


def _build_html(report: dict[str, Any]) -> str:
    """Create the complete HTML document with inline styles and escaped content."""
    analysis = report.get("analysis", {})
    summary = report.get("summary", {})
    recommendations = report.get("recommendations", [])
    if not isinstance(analysis, dict) or not isinstance(summary, dict):
        raise ValueError("Report must contain analysis and summary objects.")
    if not isinstance(recommendations, list):
        raise ValueError("Report recommendations must be an array.")

    project_name = _text(report.get("project_name", "Cloud cost report"))
    total_cost = float(analysis.get("total_monthly_cost", 0))
    budget = float(analysis.get("budget", 0))
    is_over_budget = bool(analysis.get("is_over_budget", total_cost > budget))
    status = "Over budget" if is_over_budget else "Under budget"
    status_class = "over" if is_over_budget else "under"
    variance = float(analysis.get("budget_variance", total_cost - budget))
    bar_width = min(100.0, max(0.0, total_cost / budget * 100)) if budget > 0 else 0.0

    service_costs = analysis.get("service_costs", {})
    if not isinstance(service_costs, dict):
        raise ValueError("Report service_costs must be an object.")
    service_rows = "".join(
        f"<tr><th scope=\"row\">{_text(service)}</th><td>{_inr(cost)}</td></tr>"
        for service, cost in sorted(service_costs.items(), key=lambda pair: float(pair[1]), reverse=True)
    )
    if not service_rows:
        service_rows = '<tr><td colspan="2" class="empty">No service costs available.</td></tr>'

    high_cost_services = analysis.get("high_cost_services", [])
    high_cost_html = "".join(f"<li>{_text(service)}</li>" for service in high_cost_services)
    if not high_cost_html:
        high_cost_html = '<li class="empty">No high-cost services identified.</li>'

    sorted_recommendations = sorted(
        recommendations,
        key=lambda item: float(item.get("potential_savings", 0)),
        reverse=True,
    )
    recommendation_html = "".join(
        _render_recommendation(item, index)
        for index, item in enumerate(sorted_recommendations, start=1)
    )
    if not recommendation_html:
        recommendation_html = '<p class="empty">No recommendations available.</p>'

    high_impact = summary.get("high_impact_recommendations", [])
    high_impact_html = "".join(f"<li>{_text(item)}</li>" for item in high_impact)
    if not high_impact_html:
        high_impact_html = '<li class="empty">None</li>'

    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{project_name} | Cloud cost report</title>
<style>
:root {{ color-scheme: light; --ink: #17252a; --muted: #52666d; --paper: #f3f6f5; --line: #d7e0de; --teal: #087e78; --green: #237a4b; --red: #b33a3a; --amber: #a45b08; }}
* {{ box-sizing: border-box; }}
body {{ margin: 0; background: var(--paper); color: var(--ink); font: 16px/1.5 "Segoe UI", Arial, sans-serif; }}
main {{ max-width: 1080px; margin: 0 auto; padding: 38px 24px 64px; }}
header {{ border-bottom: 1px solid var(--line); padding-bottom: 22px; }}
.eyebrow {{ color: var(--teal); font-size: 13px; font-weight: 700; text-transform: uppercase; }}
h1 {{ margin: 6px 0 0; font-size: 32px; line-height: 1.15; overflow-wrap: anywhere; }}
h2 {{ margin: 32px 0 14px; font-size: 21px; }}
.metrics {{ display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 14px; margin-top: 24px; }}
.metric {{ border: 1px solid var(--line); background: #fff; padding: 16px; border-radius: 6px; }}
.metric span {{ display: block; color: var(--muted); font-size: 13px; }}
.metric strong {{ display: block; margin-top: 5px; font-size: 21px; overflow-wrap: anywhere; }}
.badge {{ display: inline-block; border-radius: 3px; padding: 2px 8px; font-size: 12px; font-weight: 700; text-transform: capitalize; background: #e7eceb; color: var(--ink); }}
.badge.low, .status.under {{ background: #e1f2e8; color: var(--green); }}
.badge.medium {{ background: #fff0d9; color: var(--amber); }}
.badge.high, .status.over {{ background: #fbe4e2; color: var(--red); }}
.badge.type {{ background: #e4edf5; color: #315a78; }}
.budget-track {{ height: 14px; margin-top: 18px; border-radius: 7px; background: #dce5e3; overflow: hidden; }}
.budget-fill {{ width: {bar_width:.2f}%; height: 100%; background: var(--teal); }}
.status {{ display: inline-block; margin-top: 10px; padding: 4px 10px; border-radius: 3px; font-size: 13px; font-weight: 700; }}
.table-wrap {{ overflow-x: auto; border: 1px solid var(--line); border-radius: 6px; background: #fff; }}
table {{ width: 100%; border-collapse: collapse; }}
th, td {{ padding: 11px 14px; border-bottom: 1px solid var(--line); text-align: left; }}
td {{ text-align: right; font-variant-numeric: tabular-nums; }}
.high-cost {{ display: flex; flex-wrap: wrap; gap: 9px 24px; padding-left: 20px; }}
.recommendations {{ display: grid; gap: 12px; }}
.recommendation {{ border: 1px solid var(--line); border-left: 4px solid var(--teal); background: #fff; padding: 16px 18px; border-radius: 5px; }}
.recommendation-heading {{ display: flex; align-items: flex-start; gap: 10px; }}
.recommendation h3 {{ margin: 0; font-size: 18px; }}
.ordinal {{ color: var(--teal); font-weight: 700; font-variant-numeric: tabular-nums; }}
.recommendation-service {{ color: var(--muted); margin: 6px 0; }}
.recommendation-meta {{ display: flex; flex-wrap: wrap; align-items: center; gap: 8px 18px; }}
.saving {{ color: var(--green); }}
.providers {{ display: flex; flex-wrap: wrap; gap: 6px; margin-top: 10px; }}
.provider {{ background: #e5f1ef; color: #155e59; border-radius: 3px; padding: 3px 8px; font-size: 12px; font-weight: 600; }}
.recommendation ol {{ margin: 12px 0 0; padding-left: 24px; }}
.empty {{ color: var(--muted); font-style: italic; }}
.summary {{ display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 14px; }}
.summary-item {{ border-top: 1px solid var(--line); padding: 12px 0; }}
@media (max-width: 640px) {{ main {{ padding: 24px 16px 42px; }} h1 {{ font-size: 26px; }} .metrics, .summary {{ grid-template-columns: 1fr; }} .metric strong {{ font-size: 19px; }} }}
</style>
</head>
<body>
<main>
<header><div class="eyebrow">Cloud cost optimization report</div><h1>{project_name}</h1></header>
<section aria-labelledby="budget-title">
<h2 id="budget-title">Budget vs. cost</h2>
<div class="metrics">
  <div class="metric"><span>Monthly cost</span><strong>{_inr(total_cost)}</strong></div>
  <div class="metric"><span>Monthly budget</span><strong>{_inr(budget)}</strong></div>
  <div class="metric"><span>Variance</span><strong>{_inr(variance)}</strong></div>
</div>
<div class="budget-track" role="img" aria-label="Cost is {bar_width:.0f} percent of budget"><div class="budget-fill"></div></div>
<span class="status {status_class}">{status}</span>
</section>
<section aria-labelledby="service-title"><h2 id="service-title">Service costs</h2>
<div class="table-wrap"><table><thead><tr><th scope="col">Service</th><th scope="col">Monthly cost</th></tr></thead><tbody>{service_rows}</tbody></table></div>
</section>
<section aria-labelledby="high-cost-title"><h2 id="high-cost-title">High-cost services</h2><ul class="high-cost">{high_cost_html}</ul></section>
<section aria-labelledby="recommendations-title"><h2 id="recommendations-title">Recommendations</h2><div class="recommendations">{recommendation_html}</div></section>
<section aria-labelledby="summary-title"><h2 id="summary-title">Summary</h2>
<div class="summary">
  <div class="summary-item"><span>Total potential savings</span><strong>{_inr(summary.get('total_potential_savings', 0))}</strong></div>
  <div class="summary-item"><span>Savings percentage</span><strong>{_text(summary.get('savings_percentage', 0))}%</strong></div>
  <div class="summary-item"><span>Recommendations</span><strong>{_text(summary.get('recommendations_count', len(recommendations)))}</strong></div>
  <div class="summary-item"><span>High-impact recommendations</span><ul>{high_impact_html}</ul></div>
</div>
</section>
</main>
</body>
</html>
"""


def export_html(report_path: str | Path, output_path: str | Path) -> None:
    """Write a self-contained HTML report atomically using UTF-8 encoding."""
    report_file = Path(report_path)
    if not report_file.is_file():
        raise FileNotFoundError(f"Cost report file not found: {report_file}")
    try:
        report = json.loads(report_file.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"Cost report is not valid JSON: {exc}") from exc
    if not isinstance(report, dict):
        raise ValueError("Cost report must contain a JSON object.")

    html_document = _build_html(report)
    output_file = Path(output_path)
    output_file.parent.mkdir(parents=True, exist_ok=True)

    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=output_file.parent,
            prefix=f".{output_file.name}.",
            suffix=".tmp",
            delete=False,
        ) as temporary_file:
            temporary_file.write(html_document)
            temporary_path = Path(temporary_file.name)
        os.replace(temporary_path, output_file)
    finally:
        if temporary_path is not None and temporary_path.exists():
            temporary_path.unlink()
