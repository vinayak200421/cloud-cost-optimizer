"""Menu-driven command-line interface for the cloud cost optimizer."""

from __future__ import annotations

import json
import shutil
import time
from pathlib import Path
from typing import Any

from analyzer import analyze
from billing_generator import generate_billing
from llm_client import LLMResponseError
from profile_extractor import NO_MONTHLY_BUDGET_MESSAGE, extract_profile
from report_html import export_html


PROJECT_DESCRIPTION_PATH = Path("project_description.txt")
PROJECT_PROFILE_PATH = Path("project_profile.json")
MOCK_BILLING_PATH = Path("mock_billing.json")
REPORT_PATH = Path("cost_optimization_report.json")
OUTPUT_DIRECTORY = Path("output")


def format_inr(amount: float) -> str:
    """Format an amount as INR with separators and two decimal places."""
    return f"INR {amount:,.2f}"


def _read_report() -> dict[str, Any]:
    """Load the generated report from its project-root path."""
    try:
        report = json.loads(REPORT_PATH.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"The report file is not valid JSON: {exc}") from exc
    if not isinstance(report, dict):
        raise ValueError("The report file must contain a JSON object.")
    return report


def enter_new_project_description() -> None:
    """Read a multi-line description, save it, and extract its profile."""
    while True:
        print("Enter the project description. Submit an empty line to finish:")
        lines: list[str] = []
        while True:
            line = input()
            if line == "":
                break
            lines.append(line)

        description = "\n".join(lines).strip()
        if not description:
            print("Description is empty; nothing was saved.")
            return

        PROJECT_DESCRIPTION_PATH.write_text(description + "\n", encoding="utf-8")
        try:
            profile = extract_profile(PROJECT_DESCRIPTION_PATH, PROJECT_PROFILE_PATH)
        except ValueError as exc:
            if str(exc) != NO_MONTHLY_BUDGET_MESSAGE:
                raise
            print(exc)
            continue
        break

    print(f"Project: {profile['name']}")
    print(f"Monthly budget: {format_inr(profile['budget_inr_per_month'])}")
    tech_stack = profile.get("tech_stack", {})
    if tech_stack:
        print("Tech stack:")
        for area, technology in tech_stack.items():
            print(f"  {area}: {technology}")
    else:
        print("Tech stack: none mentioned")


def run_complete_cost_analysis() -> None:
    """Ensure a profile exists, run billing and analysis, and print cost totals."""
    if not PROJECT_PROFILE_PATH.is_file():
        if PROJECT_DESCRIPTION_PATH.is_file():
            print("Project profile is missing; extracting it from project_description.txt...")
            extract_profile(PROJECT_DESCRIPTION_PATH, PROJECT_PROFILE_PATH)
        else:
            print("No project profile found. Choose option 1 to enter a project description.")
            return

    print("Generating synthetic billing...")
    generate_billing(PROJECT_PROFILE_PATH, MOCK_BILLING_PATH)
    time.sleep(5)
    print("Analyzing costs and generating recommendations...")
    report = analyze(PROJECT_PROFILE_PATH, MOCK_BILLING_PATH, REPORT_PATH)

    analysis = report["analysis"]
    budget_status = "OVER BUDGET" if analysis["is_over_budget"] else "UNDER BUDGET"
    print(f"Total cost: {format_inr(analysis['total_monthly_cost'])}")
    print(f"Budget: {format_inr(analysis['budget'])}")
    print(f"Variance: {format_inr(analysis['budget_variance'])}")
    print(f"Status: {budget_status}")


def view_recommendations() -> None:
    """Print recommendations and their savings summary from the saved report."""
    if not REPORT_PATH.is_file():
        print("No cost report found. Choose option 2 to run a complete cost analysis.")
        return

    report = _read_report()
    for index, recommendation in enumerate(report.get("recommendations", []), start=1):
        print(f"{index}. {recommendation['title']}")
        print(f"   Service: {recommendation['service']}")
        print(f"   Current cost: {format_inr(recommendation['current_cost'])}")
        print(f"   Potential savings: {format_inr(recommendation['potential_savings'])}")
        print(f"   Effort: {recommendation['implementation_effort']}")
        print(f"   Risk: {recommendation['risk_level']}")
        print(f"   Providers: {', '.join(recommendation['cloud_providers'])}")
        print("   Steps:")
        for step in recommendation["steps"]:
            print(f"     - {step}")

    summary = report["summary"]
    print(f"Total potential savings: {format_inr(summary['total_potential_savings'])}")
    print(f"Savings percentage: {summary['savings_percentage']:.2f}%")


def export_report() -> None:
    """Copy the JSON report and export its self-contained HTML version."""
    if not REPORT_PATH.is_file():
        print("No cost report found. Choose option 2 to run a complete cost analysis.")
        return

    OUTPUT_DIRECTORY.mkdir(parents=True, exist_ok=True)
    exported_json = OUTPUT_DIRECTORY / REPORT_PATH.name
    exported_html = OUTPUT_DIRECTORY / REPORT_PATH.with_suffix(".html").name
    shutil.copyfile(REPORT_PATH, exported_json)
    export_html(REPORT_PATH, exported_html)
    print(f"JSON report exported to {exported_json}")
    print(f"HTML report exported to {exported_html}")


def _print_menu() -> None:
    """Display available CLI actions."""
    print("\nAI-Powered Cloud Cost Optimizer")
    print("1. Enter new project description")
    print("2. Run Complete Cost Analysis")
    print("3. View Recommendations")
    print("4. Export Report")
    print("5. Exit")


def main() -> None:
    """Run the interactive menu until the user exits or closes input."""
    actions = {
        "1": enter_new_project_description,
        "2": run_complete_cost_analysis,
        "3": view_recommendations,
        "4": export_report,
    }

    while True:
        _print_menu()
        try:
            choice = input("Choose an option: ").strip()
            if choice == "5":
                print("Goodbye.")
                return
            action = actions.get(choice)
            if action is None:
                print("Invalid option. Choose a number from 1 to 5.")
                continue
            try:
                action()
            except (LLMResponseError, FileNotFoundError, ValueError) as exc:
                print(f"Error: {exc}")
        except KeyboardInterrupt:
            print("\nInterrupted. Goodbye.")
            return
        except EOFError:
            print("\nInput closed. Goodbye.")
            return


if __name__ == "__main__":
    main()
