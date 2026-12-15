"""Compute cloud costs and generate validated optimization recommendations."""

from __future__ import annotations

import json
import os
import re
import tempfile
from collections import defaultdict
from pathlib import Path
from typing import Any

from jsonschema import ValidationError, validate

from llm_client import LLMResponseError, call_llm_json
from prompts import STRICT_JSON_SYSTEM, optimization_prompt
from schemas import BILLING_SCHEMA, PROFILE_SCHEMA, RECOMMENDATIONS_SCHEMA, REPORT_SCHEMA


class AnalysisError(ValueError):
    """Raised when input data or generated recommendations fail validation."""


class RecommendationValidationError(AnalysisError):
    """Raised for recommendation count violations eligible for one retry."""


_QUANTIFIED_CLAIM = re.compile(
    r"(?<![\w.])(\d[\d,]*(?:\.\d+)?)\s*(?:[-\u2010-\u2015]\s*)?"
    r"(k|m)?\s*(hours?|hrs?|gb|tb|mb|requests?|invocations?|users?|"
    r"instances?|clusters?|cores?|vcpus?|months?|years?|weeks?|days?|"
    r"percent|%|inr)(?![a-z])",
    re.IGNORECASE,
)


def _canonical_unit(unit: str) -> str:
    """Normalize common quantity units before matching claims to billing."""
    normalized = unit.casefold()
    aliases = {
        "hour": "hours", "hr": "hours", "hrs": "hours",
        "request": "requests", "invocation": "invocations", "user": "users",
        "instance": "instances", "cluster": "clusters", "core": "cores",
        "vcpu": "vcpus", "month": "months", "year": "years",
        "week": "weeks", "day": "days", "%": "percent",
    }
    return aliases.get(normalized, normalized)


def _unsupported_numeric_claims(
    recommendations: list[dict[str, Any]],
    billing_records: list[dict[str, Any]],
) -> list[str]:
    """Find quantified claims in recommendation prose absent from billing."""
    billing_facts: set[tuple[float, str]] = set()
    for record in billing_records:
        quantity = float(record["usage_quantity"])
        billing_facts.add((quantity, _canonical_unit(record["unit"])))
        billing_facts.add((round(float(record["cost_inr"]), 2), "inr"))

    unsupported: list[str] = []
    for recommendation in recommendations:
        prose = " ".join(
            [recommendation["title"], recommendation["description"], *recommendation["steps"]]
        )
        for match in _QUANTIFIED_CLAIM.finditer(prose):
            value = float(match.group(1).replace(",", ""))
            scale = match.group(2)
            if scale:
                value *= 1_000 if scale.casefold() == "k" else 1_000_000
            unit = _canonical_unit(match.group(3))
            if (value, unit) not in billing_facts:
                unsupported.append(f"{match.group(1)} {match.group(3)}")
    return sorted(set(unsupported))


def _read_json(path_value: str | Path, label: str) -> Any:
    """Read a UTF-8 JSON file, reporting a useful input-specific error."""
    path = Path(path_value)
    if not path.is_file():
        raise FileNotFoundError(f"{label} file not found: {path}")
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise AnalysisError(f"{label} file is not valid JSON: {exc}") from exc


def _validate_input(value: Any, schema: dict[str, Any], label: str) -> None:
    """Validate an input document and include the failing JSON path in errors."""
    try:
        validate(instance=value, schema=schema)
    except ValidationError as exc:
        location = ".".join(str(part) for part in exc.absolute_path) or "root"
        raise AnalysisError(f"{label} schema invalid at {location}: {exc.message}") from exc


def _recommendations_from_response(data: Any) -> list[dict[str, Any]]:
    """Validate and unwrap the LLM's recommendations object."""
    if not isinstance(data, dict) or not isinstance(data.get("recommendations"), list):
        raise AnalysisError("Recommendations response must contain a recommendations array.")
    count = len(data["recommendations"])
    if not 6 <= count <= 10:
        raise RecommendationValidationError(
            f"expected 6-10 recommendations but received {count}"
        )
    _validate_input(data, RECOMMENDATIONS_SCHEMA, "Recommendations")
    return data["recommendations"]


def _needs_retry(
    recommendations: list[dict[str, Any]],
    paid_services: set[str],
    billing_records: list[dict[str, Any]],
) -> str | None:
    """Return a correction reason when count or required alternative is missing."""
    if not 6 <= len(recommendations) <= 10:
        return f"expected 6-10 recommendations but received {len(recommendations)}"

    has_paid_alternative = any(
        item["recommendation_type"] in {"open_source", "free_tier"}
        and item["service"].casefold() in paid_services
        for item in recommendations
    )
    if not has_paid_alternative:
        return "include an open_source or free_tier alternative to a paid service in the billing"

    provider_aliases = {
        "AWS": ("aws", "amazon"),
        "Azure": ("azure",),
        "GCP": ("gcp", "google cloud"),
    }
    for target, aliases in provider_aliases.items():
        if not any(
            any(alias in provider.casefold() for alias in aliases)
            for item in recommendations
            for provider in item["cloud_providers"]
        ):
            return f"include at least one recommendation targeting {target}"

    has_open_source = any(
        item["recommendation_type"] == "open_source"
        and any(provider.casefold() == "open source" for provider in item["cloud_providers"])
        for item in recommendations
    )
    if any(item["recommendation_type"] == "open_source" for item in recommendations) and not has_open_source:
        return 'include "Open Source" in cloud_providers for open-source recommendations'

    unsupported_claims = _unsupported_numeric_claims(recommendations, billing_records)
    if unsupported_claims:
        claims = ", ".join(unsupported_claims)
        return f"remove unsupported numeric claim(s) from recommendation text: {claims}"
    return None


def _normalize_recommendations(
    recommendations: list[dict[str, Any]],
    service_costs: dict[str, float],
    total_monthly_cost: float,
) -> list[dict[str, Any]]:
    """Replace hallucinated service costs and cap individual and total savings."""
    actual_costs = {service.casefold(): cost for service, cost in service_costs.items()}
    normalized: list[dict[str, Any]] = []

    for recommendation in recommendations:
        item = dict(recommendation)
        service = item["service"]
        actual_cost = actual_costs.get(service.casefold())
        if actual_cost is not None:
            item["current_cost"] = round(actual_cost, 2)
        else:
            item["current_cost"] = round(max(0.0, float(item["current_cost"])), 2)

        item["potential_savings"] = round(
            min(max(0.0, float(item["potential_savings"])), item["current_cost"]),
            2,
        )
        normalized.append(item)

    savings_total = sum(item["potential_savings"] for item in normalized)
    if savings_total > total_monthly_cost and savings_total > 0:
        scale = total_monthly_cost / savings_total
        for item in normalized:
            item["potential_savings"] = round(item["potential_savings"] * scale, 2)

        # Correct any cent-level excess introduced by independent rounding.
        excess = round(sum(item["potential_savings"] for item in normalized) - total_monthly_cost, 2)
        for item in reversed(normalized):
            if excess <= 0:
                break
            reduction = min(item["potential_savings"], excess)
            item["potential_savings"] = round(item["potential_savings"] - reduction, 2)
            excess = round(excess - reduction, 2)

    return normalized


def _write_report(report: dict[str, Any], output_path: str | Path) -> None:
    """Atomically write a validated report without disturbing old output on failure."""
    _validate_input(report, REPORT_SCHEMA, "Cost report")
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
            json.dump(report, temporary_file, indent=2, ensure_ascii=False)
            temporary_file.write("\n")
            temporary_path = Path(temporary_file.name)
        os.replace(temporary_path, output_file)
    finally:
        if temporary_path is not None and temporary_path.exists():
            temporary_path.unlink()


def analyze(
    profile_path: str | Path,
    billing_path: str | Path,
    output_path: str | Path,
) -> dict[str, Any]:
    """Analyze billing and write a cost optimization report.

    For multi-month billing, the analysis uses only the latest month represented
    in the billing records. This prevents totals from multiple months being
    compared with a single-month budget.
    """
    profile = _read_json(profile_path, "Project profile")
    _validate_input(profile, PROFILE_SCHEMA, "Project profile")
    if not isinstance(profile, dict):
        raise AnalysisError("Project profile must be a JSON object.")

    billing = _read_json(billing_path, "Billing")
    if not isinstance(billing, list):
        raise AnalysisError("Billing file must contain a JSON array.")
    _validate_input({"records": billing}, BILLING_SCHEMA, "Billing")
    if not billing:
        raise AnalysisError("Billing file contains no records.")

    analysis_month = max(record["month"] for record in billing)
    latest_records = [record for record in billing if record["month"] == analysis_month]
    service_totals: dict[str, float] = defaultdict(float)
    for record in latest_records:
        service_totals[record["service"]] += float(record["cost_inr"])

    service_costs = {
        service: round(cost, 2)
        for service, cost in sorted(service_totals.items(), key=lambda pair: pair[0].casefold())
    }
    total_monthly_cost = round(sum(service_costs.values()), 2)
    budget = float(profile["budget_inr_per_month"])
    budget_variance = round(total_monthly_cost - budget, 2)

    top_three = {
        service
        for service, _ in sorted(service_costs.items(), key=lambda pair: pair[1], reverse=True)[:3]
    }
    high_cost_services = [
        service
        for service, cost in sorted(service_costs.items(), key=lambda pair: pair[1], reverse=True)
        if cost >= total_monthly_cost * 0.20 or service in top_three
    ]

    base_prompt = optimization_prompt(
        profile_json=json.dumps(profile, ensure_ascii=False),
        billing_json=json.dumps(latest_records, ensure_ascii=False),
        service_costs_json=json.dumps(service_costs, ensure_ascii=False),
        total_monthly_cost=total_monthly_cost,
        budget=budget,
    )
    paid_services = {service.casefold() for service in service_costs}
    recommendations: list[dict[str, Any]] | None = None
    retry_reason: str | None = None

    for attempt in range(2):
        prompt = base_prompt
        if attempt == 1:
            prompt += (
                "\n\nCorrection required: "
                f"{retry_reason}. Return 6-10 schema-valid recommendations and include "
                "at least one open_source or free_tier alternative to a paid service in the billing."
            )

        try:
            data = call_llm_json(
                system_prompt=STRICT_JSON_SYSTEM,
                user_prompt=prompt,
                schema=RECOMMENDATIONS_SCHEMA,
            )
            recommendations = _recommendations_from_response(data)
        except RecommendationValidationError as exc:
            retry_reason = str(exc)
            if attempt == 0:
                continue
            raise AnalysisError(
                f"Recommendation generation failed after one retry: {retry_reason}"
            ) from exc
        except LLMResponseError as exc:
            if attempt == 0 and "invalid JSON or JSON Schema" in str(exc):
                retry_reason = str(exc)
                continue
            raise

        retry_reason = _needs_retry(recommendations, paid_services, latest_records)
        if retry_reason is None:
            break

    if retry_reason is not None or recommendations is None:
        raise AnalysisError(f"Recommendation generation failed after one retry: {retry_reason}")

    recommendations = _normalize_recommendations(
        recommendations,
        service_costs,
        total_monthly_cost,
    )
    total_potential_savings = round(
        sum(item["potential_savings"] for item in recommendations),
        2,
    )
    savings_percentage = (
        round(total_potential_savings / total_monthly_cost * 100, 2)
        if total_monthly_cost
        else 0.0
    )
    high_impact_recommendations = [
        item["title"]
        for item in recommendations
        if item["potential_savings"] >= total_monthly_cost * 0.15
    ]

    report = {
        "project_name": profile["name"],
        "analysis": {
            "analysis_month": analysis_month,
            "total_monthly_cost": total_monthly_cost,
            "budget": budget,
            "budget_variance": budget_variance,
            "service_costs": service_costs,
            "high_cost_services": high_cost_services,
            "is_over_budget": total_monthly_cost > budget,
        },
        "recommendations": recommendations,
        "summary": {
            "total_potential_savings": total_potential_savings,
            "savings_percentage": savings_percentage,
            "recommendations_count": len(recommendations),
            "high_impact_recommendations": high_impact_recommendations,
        },
    }
    _write_report(report, output_path)
    return report
