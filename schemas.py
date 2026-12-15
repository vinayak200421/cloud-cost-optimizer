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


BILLING_SCHEMA: dict[str, Any] = {
    "type": "object",
    "required": ["records"],
    "properties": {
        "records": {
            "type": "array",
            "items": {
                "type": "object",
                "required": [
                    "month",
                    "service",
                    "resource_id",
                    "region",
                    "usage_type",
                    "usage_quantity",
                    "unit",
                    "cost_inr",
                    "desc",
                ],
                "properties": {
                    "month": {
                        "type": "string",
                        "pattern": "^[0-9]{4}-[0-9]{2}$",
                    },
                    "service": {"type": "string", "minLength": 1},
                    "resource_id": {"type": "string", "minLength": 1},
                    "region": {"type": "string", "minLength": 1},
                    "usage_type": {"type": "string", "minLength": 1},
                    "usage_quantity": {"type": "number", "minimum": 0},
                    "unit": {"type": "string", "minLength": 1},
                    "cost_inr": {"type": "number", "exclusiveMinimum": 0},
                    "desc": {"type": "string", "minLength": 1},
                },
                "additionalProperties": False,
            },
        },
    },
    "additionalProperties": False,
}
