"""Cross-provider and open-source service categorization checks."""

import pytest

from categories import categorize


@pytest.mark.parametrize(
    "service",
    [
        "AWS EC2",
        "AWS Lambda",
        "Amazon RDS",
        "DynamoDB",
        "Amazon S3",
        "S3 Glacier",
        "CloudFront",
        "Route 53",
        "CloudWatch",
        "Azure Virtual Machines",
        "Azure Functions",
        "Azure SQL Database",
        "Azure Blob Storage",
        "Azure CDN",
        "Azure Monitor",
        "GCP Compute Engine",
        "Cloud Run",
        "Cloud SQL",
        "Cloud Storage",
        "Cloud CDN",
        "Cloud Monitoring",
        "Kubernetes",
        "Docker",
        "PostgreSQL",
        "Redis",
        "MinIO object storage",
        "Prometheus",
        "Grafana",
        "Nginx",
        "OpenTelemetry",
    ],
)
def test_common_cloud_and_open_source_services_are_categorized(service: str) -> None:
    assert categorize(service) != "other", f"Uncategorized service: {service}"