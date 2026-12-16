"""Tests for the LLM prompt constraints requested by the assignment."""

from prompts import (
    billing_generation_prompt,
    optimization_prompt,
    profile_extraction_prompt,
)


def test_profile_prompt_requires_human_readable_title_case_name() -> None:
    prompt = profile_extraction_prompt("Build a market analysis tool.")

    assert "human-readable Title Case" in prompt
    assert "Title Case project title with spaces" in prompt
    assert "never return a lowercase slug" in prompt


def test_profile_prompt_uses_null_when_monthly_budget_is_missing() -> None:
    prompt = profile_extraction_prompt("Build a market analysis tool.")

    assert "if no monthly budget is stated, return null" in prompt
    assert "never 0 or a guess" in prompt
    assert 'capitalize every word and each part of a hyphenated word (for example, "E-Commerce Market Analysis Tool")' in prompt


def test_billing_prompt_discourages_enterprise_networking_for_small_projects() -> None:
    prompt = billing_generation_prompt('{"budget_inr_per_month":3000}')

    assert "Scale service and network choices" in prompt
    assert "Direct Connect" in prompt
    assert "ExpressRoute" in prompt
    assert "unless explicitly" in prompt


def test_recommendation_prompt_enforces_factual_cross_cloud_alternatives() -> None:
    prompt = " ".join(optimization_prompt("{}", "{}", 3000, 3000).split())

    assert "Never invent usage quantities" in prompt
    assert "PYTHON-COMPUTED SERVICE COSTS" in prompt
    assert "BILLING:" not in prompt
    assert "savings percentages" in prompt
    assert 'do not claim "1-year" or' in prompt
    assert 'implementation_effort and risk_level must be exactly the lowercase strings "low", "medium", or "high"' in prompt
    assert "at least 3 distinct providers in cloud_providers from AWS, Azure, GCP, and Open Source" in prompt
    assert "the project's current cloud may count" in prompt
    assert "at least one open-source or free-tier recommendation" in prompt
    assert "self-hosted MongoDB Community, Prometheus/Grafana, or Caddy" in prompt
    assert 'cloud_providers must include "Open Source"' in prompt
    assert "Do not recommend replacing a service with itself" in prompt
    assert "Avoid steps that add new paid infrastructure" in prompt
    assert "do not launch, provision, or add paid EC2/VM instances" in prompt
    assert "EKS/Kubernetes clusters" in prompt
    assert "Prioritize optimizations within the project's current cloud first" in prompt
    assert "cross-cloud migrations no more than twice" in prompt
    assert "egress and migration costs as risks" in prompt
    assert "potential_savings must be strictly less than current_cost" in prompt
    assert "only when the billed service is removed entirely" in prompt
    assert "Do not invent technical capabilities or configuration options" in prompt
    assert "Every implementation step must be valid for the named service" in prompt
    assert "highest-cost services first" in prompt