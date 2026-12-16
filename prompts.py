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
Scale service and network choices to the project's described traffic and budget.
For monthly budgets up to INR 100,000, use basic low-cost networking and avoid
enterprise networking such as dedicated private links, Direct Connect,
ExpressRoute, Cloud Interconnect, or enterprise firewalls unless explicitly
required by the project description.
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
and cloud_providers. implementation_effort and risk_level must be exactly the
lowercase strings "low", "medium", or "high". Use the Python-computed service costs as current_cost.
Use only numeric usage and cost figures present in the supplied billing and
Python-computed totals. Never invent usage quantities, instance counts, traffic,
resource sizes, contract terms, time periods, savings percentages, or other numeric
facts in titles, descriptions, or steps. For example, do not claim "1-year" or
"30% savings" unless that exact figure is supported by the input data. The
potential_savings and current_cost fields may contain realistic numeric INR estimates.
To avoid unsupported claims, do not use digits or numerical quantities in title,
description, or steps; express recommendations qualitatively. Numeric current_cost
and potential_savings fields are the only exceptions. Do not spell out quantities
as words either (for example, "one-year", "twelve-month", or "two weeks"); omit
unsupported durations entirely.
Keep savings realistic and within the current service cost.
Provide at least one actionable alternative targeting each of AWS, Azure, and GCP;
include the target provider in cloud_providers for each such recommendation.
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
Do not assume free-tier eligibility, limits, or pricing unless the input explicitly
establishes them; prefer the open-source option when eligibility is unknown.
Do not describe Lambda reserved concurrency as a pricing discount, and do not
recommend reserved or committed-use pricing unless billing explicitly supports the
service's eligibility and commitment terms. When migrating a billed service to
another provider, include a step to decommission, delete, or terminate its existing
billed resources; changing configuration or lifecycle policies alone does not stop
the original service's charges. Do not claim that provider accounts, subscriptions,
or spare capacity exist unless the input says so. Prometheus is for metrics, not
logs, so do not present it as a replacement for log ingestion or storage.
Never recommend replacing Nginx when it is already in the project stack or billing.
Prefer resizing or reconfiguring existing resources. recommendation_type must be one of:
open_source, free_tier, alternative_provider, right_sizing,
reserved_instances, optimization, storage_tiering."""
