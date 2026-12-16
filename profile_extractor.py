"""Extract structured project profiles from plain-English descriptions."""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path

from jsonschema import ValidationError, validate

from llm_client import call_llm_json
from prompts import profile_extraction_prompt, STRICT_JSON_SYSTEM
from schemas import PROFILE_EXTRACTION_SCHEMA, PROFILE_SCHEMA


NO_MONTHLY_BUDGET_MESSAGE = (
    "No monthly budget found in the description. Please include a budget, "
    "e.g. 'My monthly budget is 5000.'"
)


def extract_profile(description_path: str | Path, output_path: str | Path) -> dict:
    """Read a project description, extract it with the LLM, and write a JSON profile.

    Args:
        description_path: Path containing the plain-English project description.
        output_path: Path where the extracted project profile JSON will be written.

    Raises:
        ValueError: If the description file is missing or contains only whitespace.
        LLMResponseError: If the LLM response is missing or invalid.

    Returns:
        The extracted project profile as a dictionary.
    """
    description_file = Path(description_path)
    if not description_file.is_file():
        raise FileNotFoundError(
            f"Project description file not found: {description_file}"
        )

    description = description_file.read_text(encoding="utf-8").strip()
    if not description:
        raise ValueError("Project description is empty.")

    output_file = Path(output_path)
    output_file.parent.mkdir(parents=True, exist_ok=True)

    profile = call_llm_json(
        system_prompt=STRICT_JSON_SYSTEM,
        user_prompt=profile_extraction_prompt(description),
        schema=PROFILE_EXTRACTION_SCHEMA,
        max_tokens=1000,
    )

    if not isinstance(profile, dict):
        raise ValueError("Profile extraction returned a JSON array instead of an object.")

    budget = profile.get("budget_inr_per_month")
    if isinstance(budget, bool) or not isinstance(budget, (int, float)) or budget <= 0:
        raise ValueError(NO_MONTHLY_BUDGET_MESSAGE)

    try:
        validate(instance=profile, schema=PROFILE_SCHEMA)
    except ValidationError as exc:
        location = ".".join(str(part) for part in exc.absolute_path) or "root"
        raise ValueError(f"Profile schema invalid at {location}: {exc.message}") from exc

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
            json.dump(profile, temporary_file, indent=2, ensure_ascii=False)
            temporary_file.write("\n")
            temporary_path = Path(temporary_file.name)
        os.replace(temporary_path, output_file)
    finally:
        if temporary_path is not None and temporary_path.exists():
            temporary_path.unlink()

    return profile
