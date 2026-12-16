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
    records: list[dict[str, Any]] = []
    errors: list[str] = []
    actual_record_count = 0

    for attempt in range(3):
        monthly_totals: dict[str, float] = defaultdict(float)
        for record in records:
            monthly_totals[str(record.get("month", ""))] += float(record.get("cost_inr", 0))

        if attempt == 0:
            user_prompt = base_prompt
        else:
            user_prompt = (
                f"{base_prompt}\n\n"
                f"Correction attempt {attempt} of 2. Previous validation error: "
                f"{' ; '.join(errors)}. The previous response contained "
                f"{actual_record_count} records. The exact target is 16 records "
                "(the validator accepts 12-20). Use exactly one month and include "
                "at least 3 compute, 3 database, 3 storage, 3 networking, and "
                "2 monitoring records. Previous monthly totals were "
                f"{json.dumps(monthly_totals, ensure_ascii=False)}. Set the new month's "
                f"total exactly to the budget of INR {budget:.2f}; the validator accepts "
                f"INR {budget * 0.70:.2f} to INR {budget * 1.30:.2f}. "
                "Return only the required JSON object."
            )

        data: Any = None
        try:
            data = call_llm_json(
                system_prompt=STRICT_JSON_SYSTEM,
                user_prompt=user_prompt,
                schema=BILLING_SCHEMA,
                max_tokens=3500,
            )
            if isinstance(data, dict) and isinstance(data.get("records"), list):
                actual_record_count = len(data["records"])
            records = _validate_schema_and_unwrap(data)
            actual_record_count = len(records)
            _round_costs(records)
            errors = validate_billing(records, budget)
        except BillingValidationError as exc:
            errors = [str(exc)]
            if isinstance(data, dict) and isinstance(data.get("records"), list):
                actual_record_count = len(data["records"])
            records = []

        if not errors:
            break
        if attempt == 2:
            raise BillingValidationError(
                "Billing generation failed after two correction retries: "
                + "; ".join(errors)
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
