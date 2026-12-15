"""Shared cloud-service categorization used by billing and analysis."""

from __future__ import annotations


SERVICE_CATEGORY_KEYWORDS: dict[str, tuple[str, ...]] = {
    "compute": (
        "ec2", "lambda", "vm", "virtual machine", "container",
        "ecs", "eks", "gke", "compute engine", "instance",
        "kubernetes", "k8s", "docker", "cloud run", "azure functions",
    ),
    "database": (
        "rds", "mongodb", "postgres", "postgresql", "mysql", "database",
        "dynamodb", "cosmos", "redis", "sql",
    ),
    "storage": (
        "s3", "blob", "object storage", "ebs", "disk", "backup",
        "cloud storage", "storage", "snapshot", "archive", "glacier", "minio",
    ),
    "networking": (
        "cloudfront", "route 53", "route53", "load balancer", "elb",
        "vpc", "api gateway", "network", "bandwidth", "ingress",
        "egress", "data transfer", "cloudflare", "nginx", "gateway",
        "internet gateway", "nat gateway", "dns", "cdn", "proxy",
        "direct connect",
    ),
    "monitoring": (
        "cloudwatch", "monitoring", "prometheus", "grafana", "logging",
        "azure monitor", "cloud monitoring", "opentelemetry", "log analytics",
        "analytics", "new relic", "datadog",
    ),
}


def categorize(service: str) -> str:
    """Return a canonical category for a cloud service name.

    Matching is case-insensitive and falls back to ``other`` when no known
    category keyword appears in the service name.
    """
    normalized = service.strip().lower()
    if not normalized:
        return "other"

    for category, keywords in SERVICE_CATEGORY_KEYWORDS.items():
        if any(keyword in normalized for keyword in keywords):
            return category
    return "other"
