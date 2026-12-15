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


RECOMMENDATIONS_SCHEMA: dict[str, Any] = {
    "type": "object",
    "required": ["recommendations"],
    "properties": {
        "recommendations": {
            "type": "array",
            "minItems": 6,
            "maxItems": 10,
            "items": {
                "type": "object",
                "required": [
                    "title",
                    "service",
                    "current_cost",
                    "potential_savings",
                    "recommendation_type",
                    "description",
                    "implementation_effort",
                    "risk_level",
                    "steps",
                    "cloud_providers",
                ],
                "properties": {
                    "title": {"type": "string", "minLength": 1},
                    "service": {"type": "string", "minLength": 1},
                    "current_cost": {"type": "number", "minimum": 0},
                    "potential_savings": {"type": "number", "minimum": 0},
                    "recommendation_type": {
                        "type": "string",
                        "enum": [
                            "open_source",
                            "free_tier",
                            "alternative_provider",
                            "right_sizing",
                            "reserved_instances",
                            "optimization",
                            "storage_tiering",
                        ],
                    },
                    "description": {"type": "string", "minLength": 1},
                    "implementation_effort": {
                        "type": "string",
                        "enum": ["low", "medium", "high"],
                    },
                    "risk_level": {
                        "type": "string",
                        "enum": ["low", "medium", "high"],
                    },
                    "steps": {
                        "type": "array",
                        "minItems": 2,
                        "items": {"type": "string"},
                    },
                    "cloud_providers": {
                        "type": "array",
                        "minItems": 1,
                        "items": {"type": "string"},
                    },
                },
                "additionalProperties": False,
            },
        },
    },
    "additionalProperties": False,
}


REPORT_SCHEMA: dict[str, Any] = {
    "type": "object",
    "required": ["project_name", "analysis", "recommendations", "summary"],
    "properties": {
        "project_name": {"type": "string", "minLength": 1},
        "analysis": {
            "type": "object",
            "required": [
                "analysis_month",
                "total_monthly_cost",
                "budget",
                "budget_variance",
                "service_costs",
                "high_cost_services",
                "is_over_budget",
            ],
            "properties": {
                "analysis_month": {"type": "string", "pattern": "^[0-9]{4}-[0-9]{2}$"},
                "total_monthly_cost": {"type": "number", "minimum": 0},
                "budget": {"type": "number", "minimum": 0},
                "budget_variance": {"type": "number"},
                "service_costs": {
                    "type": "object",
                    "additionalProperties": {"type": "number", "minimum": 0},
                },
                "high_cost_services": {
                    "type": "array",
                    "items": {"type": "string"},
                },
                "is_over_budget": {"type": "boolean"},
            },
            "additionalProperties": False,
        },
        "recommendations": RECOMMENDATIONS_SCHEMA["properties"]["recommendations"],
        "summary": {
            "type": "object",
            "required": [
                "total_potential_savings",
                "savings_percentage",
                "recommendations_count",
                "high_impact_recommendations",
            ],
            "properties": {
                "total_potential_savings": {"type": "number", "minimum": 0},
                "savings_percentage": {"type": "number", "minimum": 0},
                "recommendations_count": {"type": "integer", "minimum": 6, "maximum": 10},
                "high_impact_recommendations": {
                    "type": "array",
                    "items": {"type": "string"},
                },
            },
            "additionalProperties": False,
        },
    },
    "additionalProperties": False,
}
