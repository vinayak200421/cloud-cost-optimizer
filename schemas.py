"""JSON Schemas used to validate LLM-generated project data."""

from typing import Any


PROFILE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "required": [
        "name",
        "budget_inr_per_month",
        "description",
        "tech_stack",
        "non_functional_requirements",
    ],
    "properties": {
        "name": {"type": "string", "minLength": 1},
        "budget_inr_per_month": {"type": "number", "minimum": 0},
        "description": {"type": "string", "minLength": 1},
        "tech_stack": {"type": "object"},
        "non_functional_requirements": {
            "type": "array",
            "items": {"type": "string"},
        },
    },
    "additionalProperties": False,
}
