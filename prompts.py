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
- name: concise, human-readable Title Case project title with spaces; capitalize every word and each part of a hyphenated word (for example, "E-Commerce Market Analysis Tool"); never return a lowercase slug or identifier
- budget_inr_per_month: if a monthly budget is stated, return its plain numeric value in INR (for example, ₹50,000 becomes 50000); if no monthly budget is stated, return null, never 0 or a guess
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
Scale service and network choices to the project's described traffic and budget.
For monthly budgets up to INR 100,000, use basic low-cost networking and avoid
enterprise networking such as dedicated private links, Direct Connect,
ExpressRoute, Cloud Interconnect, or enterprise firewalls unless explicitly
required by the project description.
Use the cloud provider named in the profile if there is one; otherwise use AWS-style
names. All cost_inr values must be positive numbers."""


def optimization_prompt(
    profile_json: str,
    service_costs_json: str,
    total_monthly_cost: float,
    budget: float,
) -> str:
    """Build the user prompt for multi-cloud optimization recommendations."""
    return f"""Analyze this project profile and Python-computed service totals:

PROFILE:
{profile_json}

PYTHON-COMPUTED SERVICE COSTS:
{service_costs_json}

PYTHON-COMPUTED TOTAL MONTHLY COST:
{total_monthly_cost}

PYTHON-COMPUTED MONTHLY BUDGET:
{budget}

Return a JSON object: {{"recommendations": [ ... 6 to 10 items ... ]}}
Each item must contain title, service, current_cost, potential_savings,
recommendation_type, description, implementation_effort, risk_level, steps,
and cloud_providers. implementation_effort and risk_level must be exactly the
lowercase strings "low", "medium", or "high". Use the Python-computed service costs as current_cost.
Use only numeric cost figures present in the Python-computed totals. Never invent
usage quantities, instance counts, traffic, resource sizes, contract terms, time
periods, savings percentages, or other numeric facts in titles, descriptions, or
steps. For example, do not claim "1-year" or "30% savings" unless that exact
figure is supported by the input data. The potential_savings and current_cost
fields may contain realistic numeric INR estimates.
Keep savings realistic and within the current service cost.
Prioritize optimizations within the project's current cloud first, including
reserved instances or savings plans when supported, right-sizing, cheaper service
tiers, and shutting down resources during off-hours when appropriate. Recommend
cross-cloud migrations no more than twice across the entire response. For each
migration, identify egress and migration costs as risks.
For recommendations that continue using paid resources, potential_savings must
be strictly less than current_cost. Use savings equal to 100% of current_cost
only when the billed service is removed entirely and no paid replacement resource
is needed.
Do not invent technical capabilities or configuration options. Every implementation
step must be valid for the named service and proposed change.
Prioritize recommendations for the highest-cost services first, ordered by their
Python-computed monthly costs.
Across all recommendations, include at least 3 distinct providers in cloud_providers
from AWS, Azure, GCP, and Open Source; the project's current cloud may count.
Include at least one open-source or free-tier recommendation that targets a paid
service present in the billing and names a specific alternative tool, such as
self-hosted MongoDB Community, Prometheus/Grafana, or Caddy. For open-source
recommendations, cloud_providers must include "Open Source". Do not recommend
replacing a service with itself or with a technology already used by the project
(for example, do not pitch Nginx as a new open-source alternative if Nginx is
already in the billing or tech stack). Avoid steps that add new paid infrastructure;
do not launch, provision, or add paid EC2/VM instances, EKS/Kubernetes clusters,
gateways, or parallel infrastructure. Reuse only existing billed resources for
self-hosted tools. A provider migration must replace an existing paid service and
include retiring that service; do not run both as added ongoing infrastructure.
Prefer resizing or reconfiguring existing resources. recommendation_type must be one of:
open_source, free_tier, alternative_provider, right_sizing,
reserved_instances, optimization, storage_tiering."""
