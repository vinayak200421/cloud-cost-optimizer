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
    assert 'capitalize every word and each part of a hyphenated word (for example, "E-Commerce Market Analysis Tool")' in prompt


def test_billing_prompt_discourages_enterprise_networking_for_small_projects() -> None:
    prompt = billing_generation_prompt('{"budget_inr_per_month":3000}')

    assert "Scale service and network choices" in prompt
    assert "Direct Connect" in prompt
    assert "ExpressRoute" in prompt
    assert "unless explicitly" in prompt


def test_recommendation_prompt_enforces_factual_cross_cloud_alternatives() -> None:
    prompt = " ".join(optimization_prompt("{}", "[]", "{}", 3000, 3000).split())

    assert "Never invent usage quantities" in prompt
    assert "savings percentages" in prompt
    assert 'do not claim "1-year" or' in prompt
    assert "do not use digits or numerical quantities in title" in prompt
    assert "Numeric current_cost and potential_savings fields are the only exceptions" in prompt
    assert 'Do not spell out quantities as words either (for example, "one-year"' in prompt
    assert 'implementation_effort and risk_level must be exactly the lowercase strings "low", "medium", or "high"' in prompt
    assert "targeting each of AWS, Azure, and GCP" in prompt
    assert "self-hosted MongoDB Community, Prometheus/Grafana, or Caddy" in prompt
    assert 'cloud_providers must include "Open Source"' in prompt
    assert "Do not recommend replacing a service with itself" in prompt
    assert "Avoid steps that add new paid infrastructure" in prompt
    assert "do not launch, provision, or add paid EC2/VM instances" in prompt
    assert "EKS/Kubernetes clusters" in prompt
    assert "Do not assume free-tier eligibility, limits, or pricing" in prompt
    assert "Do not describe Lambda reserved concurrency as a pricing discount" in prompt
    assert "unless billing explicitly supports the" in prompt
    assert "include a step to decommission, delete, or terminate its existing" in prompt
    assert "Never recommend replacing Nginx" in prompt
    assert "Prometheus is for metrics, not" in prompt