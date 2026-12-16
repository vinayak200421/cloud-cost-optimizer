"""Tests for the project profile extractor."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import patch

import pytest

from jsonschema import validate
from jsonschema.exceptions import ValidationError

from llm_client import LLMResponseError
from profile_extractor import NO_MONTHLY_BUDGET_MESSAGE, extract_profile
from schemas import PROFILE_SCHEMA


ECOMMERCE_DESCRIPTION = (
    'Hi, I want to build a market analysis tool for e-commerce. '
    'The tool should track the highest-selling products each month. '
    'For the front end, I am using React, for the backend Node.js, and '
    'MongoDB for storing the data. I\'ll use Nginx as a proxy server and '
    'AWS for hosting. My monthly budget is 3000.'
)

FOOD_DELIVERY_DESCRIPTION = (
    'We are building a food delivery app for 10,000 users per month. '
    'Budget: ₹50,000 per month. Tech stack: Node.js backend, PostgreSQL database, '
    'object storage for images, monitoring, and basic analytics. '
    'Non-functional requirements: scalability, cost efficiency, uptime monitoring.'
)


def test_empty_description_is_rejected_before_llm(tmp_path: Path) -> None:
    description_path = tmp_path / "project_description.txt"
    output_path = tmp_path / "project_profile.json"
    description_path.write_text("   \n", encoding="utf-8")

    with patch("profile_extractor.call_llm_json") as mock_llm:
        with pytest.raises(ValueError, match="empty"):
            extract_profile(description_path, output_path)

    mock_llm.assert_not_called()


def test_extract_profile_writes_indented_json(tmp_path: Path) -> None:
    description_path = tmp_path / "project_description.txt"
    output_path = tmp_path / "project_profile.json"
    description_path.write_text(ECOMMERCE_DESCRIPTION, encoding="utf-8")

    mock_profile = {
        "name": "E-commerce Market Analysis Tool",
        "budget_inr_per_month": 3000,
        "description": "Tracks monthly top-selling e-commerce products.",
        "tech_stack": {
            "frontend": "React",
            "backend": "Node.js",
            "database": "MongoDB",
            "proxy": "Nginx",
            "hosting": "AWS",
        },
        "non_functional_requirements": [],
    }

    with patch("profile_extractor.call_llm_json", return_value=mock_profile) as mock_llm:
        result = extract_profile(description_path, output_path)

    assert result == mock_profile
    assert json.loads(output_path.read_text(encoding="utf-8")) == mock_profile
    assert "\n  \"name\"" in output_path.read_text(encoding="utf-8")
    mock_llm.assert_called_once()
    assert mock_llm.call_args.kwargs["max_tokens"] == 1000


def test_missing_description_has_clear_error(tmp_path: Path) -> None:
    missing_path = tmp_path / "project_description.txt"

    with pytest.raises(FileNotFoundError, match="Project description file not found"):
        extract_profile(missing_path, tmp_path / "project_profile.json")


def test_llm_error_preserves_existing_output_and_cleans_temp_files(tmp_path: Path) -> None:
    description_path = tmp_path / "project_description.txt"
    output_path = tmp_path / "out.json"
    original_content = '{"name":"known-good-profile"}\n'
    description_path.write_text(ECOMMERCE_DESCRIPTION, encoding="utf-8")
    output_path.write_text(original_content, encoding="utf-8")

    with patch(
        "profile_extractor.call_llm_json",
        side_effect=LLMResponseError("Groq response failed"),
    ):
        with pytest.raises(LLMResponseError, match="Groq response failed"):
            extract_profile(description_path, output_path)

    assert output_path.read_text(encoding="utf-8") == original_content
    assert not [path for path in tmp_path.iterdir() if path.name.endswith(".tmp")]


@pytest.mark.parametrize("budget", [0, -1, None])
def test_profile_schema_rejects_nonpositive_budget(budget: int | None) -> None:
    profile = {
        "name": "Example",
        "budget_inr_per_month": budget,
        "description": "Example description",
        "tech_stack": {},
        "non_functional_requirements": [],
    }

    with pytest.raises(ValidationError):
        validate(instance=profile, schema=PROFILE_SCHEMA)


@pytest.mark.parametrize("budget", [None, 0, -100])
def test_missing_or_nonpositive_budget_does_not_write_profile(
    tmp_path: Path,
    budget: int | None,
) -> None:
    description_path = tmp_path / "project_description.txt"
    output_path = tmp_path / "project_profile.json"
    description_path.write_text("A project without a usable budget", encoding="utf-8")
    llm_profile = {
        "name": "Example Project",
        "budget_inr_per_month": budget,
        "description": "Example description",
        "tech_stack": {},
        "non_functional_requirements": [],
    }

    with patch("profile_extractor.call_llm_json", return_value=llm_profile):
        with pytest.raises(ValueError, match="No monthly budget found") as error:
            extract_profile(description_path, output_path)

    assert str(error.value) == NO_MONTHLY_BUDGET_MESSAGE
    assert not output_path.exists()


@pytest.mark.integration
@pytest.mark.parametrize(
    ("description", "expected_budget"),
    [(ECOMMERCE_DESCRIPTION, 3000), (FOOD_DELIVERY_DESCRIPTION, 50000)],
)
def test_real_profile_examples_have_plain_number_budgets(
    tmp_path: Path,
    description: str,
    expected_budget: int,
) -> None:
    """Run both assignment examples through the real Groq-backed extractor."""
    from dotenv import load_dotenv

    load_dotenv()
    pytest.importorskip("groq")
    import os

    if not os.getenv("GROQ_API_KEY"):
        pytest.skip("GROQ_API_KEY is not set")

    description_path = tmp_path / "project_description.txt"
    output_path = tmp_path / "project_profile.json"
    description_path.write_text(description, encoding="utf-8")

    profile = extract_profile(description_path, output_path)

    assert isinstance(profile["budget_inr_per_month"], (int, float))
    assert not isinstance(profile["budget_inr_per_month"], bool)
    assert profile["budget_inr_per_month"] == expected_budget
