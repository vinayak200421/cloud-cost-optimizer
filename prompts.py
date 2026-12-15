"""Prompt templates for the cloud cost optimizer's LLM tasks."""

from __future__ import annotations

STRICT_JSON_SYSTEM = """You are a precise JSON-generation assistant.
Return only a valid JSON object. Do not use Markdown, code fences,
comments, or any text outside the JSON. Use the requested keys and types exactly.
Use conservative, realistic estimates."""


def profile_extraction_prompt(description: str) -> str:
    """Build the user prompt for extracting a project profile."""
    return f"""Extract a structured project profile from this description:

{description}

Required JSON fields:
- name: short project name
- budget_inr_per_month: plain number in INR (for example, ₹50,000 becomes 50000)
- description: concise project summary
- tech_stack: object containing only technologies explicitly mentioned; use lowercase keys such as frontend, backend, database, proxy, and hosting
- non_functional_requirements: list of explicitly mentioned requirements; use [] if none

Return only the JSON object."""


def billing_generation_prompt(profile_json: str) -> str:
    """Build the user prompt for synthetic budget-aware billing."""
    return f"""Generate realistic synthetic cloud billing for this project profile:

{profile_json}

Return a JSON object: {{"records": [ ... exactly 16 billing line items ... ]}}
Each record must contain month (YYYY-MM), service, resource_id, region,
usage_type, usage_quantity, unit, cost_inr, and desc.
Generate all records for ONE recent month. Include at least 3 compute, 3 database,
3 storage, 3 networking, and 2 monitoring line items (the remaining 2 may belong
to any of these categories). Use recognizable services such as EC2/VM/Lambda,
RDS/MongoDB/PostgreSQL, S3/Blob/EBS, CloudFront/Load Balancer/Gateway/Nginx,
and CloudWatch/Prometheus. The sum of cost_inr for this month must be between
70% and 130% of budget_inr_per_month.
Use the cloud provider named in the profile if there is one; otherwise use AWS-style
names. All cost_inr values must be positive numbers."""


def optimization_prompt(
    profile_json: str,
    billing_json: str,
    service_costs_json: str,
    total_monthly_cost: float,
    budget: float,
) -> str:
    """Build the user prompt for multi-cloud optimization recommendations."""
    return f"""Analyze this project profile, billing data, and Python-computed totals:

PROFILE:
{profile_json}

BILLING:
{billing_json}

PYTHON-COMPUTED SERVICE COSTS:
{service_costs_json}

PYTHON-COMPUTED TOTAL MONTHLY COST:
{total_monthly_cost}

PYTHON-COMPUTED MONTHLY BUDGET:
{budget}

Return a JSON object: {{"recommendations": [ ... 6 to 10 items ... ]}}
Each item must contain title, service, current_cost, potential_savings,
recommendation_type, description, implementation_effort, risk_level, steps,
and cloud_providers. Use the Python-computed service costs as current_cost.
Keep savings realistic and within the current service cost. Give alternatives
across AWS, Azure, GCP, and open-source/free-tier options where appropriate.
Include at least one open-source or free-tier alternative to a paid service
that appears in the billing. recommendation_type must be one of:
open_source, free_tier, alternative_provider, right_sizing,
reserved_instances, optimization, storage_tiering."""
