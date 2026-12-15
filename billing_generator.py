"""Generate and validate synthetic cloud billing for a project profile."""

from __future__ import annotations

import json
import os
import tempfile
from collections import defaultdict
from pathlib import Path
from typing import Any

from jsonschema import ValidationError, validate

from categories import categorize
from llm_client import call_llm_json
from prompts import billing_generation_prompt, STRICT_JSON_SYSTEM
from schemas import BILLING_SCHEMA, PROFILE_SCHEMA


REQUIRED_CATEGORIES = {"compute", "database", "storage", "networking", "monitoring"}


class BillingValidationError(ValueError):
    """Raised when generated billing fails required code-side validation."""


def _read_profile(profile_path: str | Path) -> dict[str, Any]:
    """Read and validate a project profile JSON file."""
    path = Path(profile_path)
    if not path.is_file():
        raise FileNotFoundError(f"Project profile file not found: {path}")

    try:
        profile = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"Project profile is not valid JSON: {exc}") from exc

    try:
        validate(instance=profile, schema=PROFILE_SCHEMA)
    except ValidationError as exc:
        location = ".".join(str(part) for part in exc.absolute_path) or "root"
        raise ValueError(f"Project profile schema invalid at {location}: {exc.message}") from exc

    if not isinstance(profile, dict):
        raise ValueError("Project profile must be a JSON object.")
    return profile


def validate_billing(records: list[dict[str, Any]], budget: float) -> list[str]:
    """Return validation errors for billing count, categories, and monthly totals."""
    errors: list[str] = []

    if not 12 <= len(records) <= 20:
        errors.append(f"record count must be 12-20; received {len(records)}")

    categories = {categorize(str(record.get("service", ""))) for record in records}
    missing_categories = sorted(REQUIRED_CATEGORIES - categories)
    if missing_categories:
        errors.append("missing service categories: " + ", ".join(missing_categories))

    monthly_totals: dict[str, float] = defaultdict(float)
    months = {str(record.get("month", "")) for record in records}
    if not 1 <= len(months) <= 2:
        errors.append(f"billing must cover one or two months; received {len(months)}")

    for record in records:
        month = str(record.get("month", ""))
        cost = record.get("cost_inr")
        if isinstance(cost, (int, float)) and not isinstance(cost, bool):
            monthly_totals[month] += float(cost)

    lower_bound = budget * 0.70
    upper_bound = budget * 1.30
    for month in sorted(monthly_totals):
        total = monthly_totals[month]
        if total < lower_bound or total > upper_bound:
            errors.append(
                f"month {month} total INR {total:.2f} is outside "
                f"INR {lower_bound:.2f}-{upper_bound:.2f}"
            )

    if not monthly_totals:
        errors.append("no valid monthly cost totals were found")

    return errors


def _validate_schema_and_unwrap(profile_data: dict[str, Any] | list[Any]) -> list[dict[str, Any]]:
    """Validate an LLM billing object and unwrap its records array."""
    if not isinstance(profile_data, dict):
        raise BillingValidationError("LLM billing response must be a JSON object.")

    try:
        validate(instance=profile_data, schema=BILLING_SCHEMA)
    except ValidationError as exc:
        location = ".".join(str(part) for part in exc.absolute_path) or "root"
        raise BillingValidationError(
            f"LLM billing schema invalid at {location}: {exc.message}"
        ) from exc

    records = profile_data["records"]
    if not isinstance(records, list):
        raise BillingValidationError("LLM billing records must be an array.")
    return records


def _round_costs(records: list[dict[str, Any]]) -> None:
    """Normalize billing costs to two-decimal INR precision in place."""
    for record in records:
        record["cost_inr"] = round(float(record["cost_inr"]), 2)
        if record["cost_inr"] <= 0:
            raise BillingValidationError(
                "A cost_inr value rounds to zero at two-decimal INR precision."
            )


def generate_billing(profile_path: str | Path, output_path: str | Path) -> list[dict[str, Any]]:
    """Generate, validate, and write synthetic billing as a plain JSON array."""
    profile = _read_profile(profile_path)
    budget = float(profile["budget_inr_per_month"])

    base_prompt = billing_generation_prompt(json.dumps(profile, ensure_ascii=False))

    try:
        data = call_llm_json(
            system_prompt=STRICT_JSON_SYSTEM,
            user_prompt=base_prompt,
            schema=BILLING_SCHEMA,
        )
        records = _validate_schema_and_unwrap(data)
        _round_costs(records)
        errors = validate_billing(records, budget)
    except BillingValidationError as exc:
        errors = [str(exc)]
        records = []

    if errors:
        totals = {
            month: sum(
                float(record["cost_inr"])
                for record in records
                if record.get("month") == month
            )
            for month in sorted({str(record.get("month", "")) for record in records})
        }
        retry_prompt = (
            f"{base_prompt}\n\n"
            f"Your previous billing failed code-side validation: {'; '.join(errors)}. "
            "You must include at least one line matching each category: compute, database, "
            "storage, networking, and monitoring. Do not omit networking. "
            f"The monthly budget is INR {budget:.2f}. Actual monthly totals are "
            f"{json.dumps(totals, ensure_ascii=False)}. Revise the billing so every month "
            f"totals exactly INR {budget:.2f}, while using exactly 12 records and "
            "all five categories. Use exactly one month. Do not use more than 12 records "
            "or add extra months. "
            "Return the required JSON object."
        )
        try:
            data = call_llm_json(
                system_prompt=STRICT_JSON_SYSTEM,
                user_prompt=retry_prompt,
                schema=BILLING_SCHEMA,
            )
            records = _validate_schema_and_unwrap(data)
            _round_costs(records)
            retry_errors = validate_billing(records, budget)
        except BillingValidationError as exc:
            retry_errors = [str(exc)]
            records = []

        if retry_errors:
            raise BillingValidationError(
                "Billing generation failed after one correction retry: "
                + "; ".join(retry_errors)
            )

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
            json.dump(records, temporary_file, indent=2, ensure_ascii=False)
            temporary_file.write("\n")
            temporary_path = Path(temporary_file.name)
        os.replace(temporary_path, output_file)
    finally:
        if temporary_path is not None and temporary_path.exists():
            temporary_path.unlink()

    return records
