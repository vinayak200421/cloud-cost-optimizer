# AI-Powered Cloud Cost Optimizer

A menu-driven Python CLI that turns a plain-English project description into a
structured profile, generates synthetic cloud billing, calculates monthly
costs, and produces validated optimization recommendations and an HTML report.

## Pipeline

```text
project_description.txt
        |
        v
  LLM profile extraction ------> project_profile.json
        |                               |
        |                               v
        +----------------------> LLM synthetic billing
                                        |
                                        v
                                  mock_billing.json
                                        |
                        +---------------+---------------+
                        |                               |
                        v                               v
             Python cost arithmetic          LLM recommendations
                        |                               |
                        +---------------+---------------+
                                        |
                                        v
                         validated cost_optimization_report.json
                                        |
                                        v
                              self-contained HTML export
```

The profile, billing, and recommendations are the only LLM-generated stages.
Cost totals, budget variance, service rankings, and savings summaries are
computed in Python.

## Requirements and setup

- Python 3.10 or later
- A Groq API key

Create and activate a virtual environment:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

On macOS or Linux, activate it with:

```sh
source .venv/bin/activate
```

Install dependencies and configure the environment:

```sh
pip install -r requirements.txt
```

Copy `.env.example` to `.env`, then set `GROQ_API_KEY` to your Groq API key and
`LLM_MODEL` to `openai/gpt-oss-20b`:

```powershell
Copy-Item .env.example .env
```

Keep `.env` local. **Never commit `.env` or an API key.**

## Run

```sh
python cost_optimizer.py
```

Choose from the interactive menu:

1. **Enter new project description** — enter a multi-line description; submit
   an empty line to finish. The description is saved and sent to the LLM for
   profile extraction.
2. **Run Complete Cost Analysis** — creates a missing profile from the saved
   description if needed, generates synthetic billing, computes costs, and
   saves a fresh report. Use this option to refresh the saved report.
3. **View Recommendations** — displays recommendations from the most recent
   saved report; it does not rerun the analysis.
4. **Export Report** — exports the current JSON report and a self-contained HTML
   report into `output/`.
5. **Exit** — closes the CLI.

The working files (`project_description.txt`, `project_profile.json`,
`mock_billing.json`, and `cost_optimization_report.json`) are written to the
current working directory.

### Example session transcript

This abbreviated transcript shows the menu flow; exact LLM-generated profile
and recommendation text can vary.

```text
AI-Powered Cloud Cost Optimizer
1. Enter new project description
2. Run Complete Cost Analysis
3. View Recommendations
4. Export Report
5. Exit
Choose an option: 1
Enter the project description. Submit an empty line to finish:
Build an e-commerce market analysis tool. Monthly budget: INR 3,000.

Project: Market Analysis Tool
Monthly budget: INR 3,000.00

Choose an option: 2
Generating synthetic billing...
Analyzing costs and generating recommendations...
Total cost: INR 3,605.00
Budget: INR 3,000.00
Variance: INR 605.00
Status: OVER BUDGET

Choose an option: 3
1. Switch EC2 On-Demand to Reserved Instances
...
Total potential savings: INR 790.00
Savings percentage: 21.91%

Choose an option: 4
JSON report exported to output\cost_optimization_report.json
HTML report exported to output\cost_optimization_report.html
```

## Sample outputs

The example descriptions are in [`samples/ecommerce/`](samples/ecommerce/) and
[`samples/food_delivery/`](samples/food_delivery/). Each completed sample
contains the description, extracted profile, generated billing, JSON report,
and HTML report.

The descriptions are present, but the generated artifacts could not be
completed in this run because the Groq API daily request limit was reached.
They have not been fabricated or manually edited.

## Project structure

```text
.
├── analyzer.py                 # Python cost arithmetic and recommendations
├── billing_generator.py        # Synthetic billing generation and validation
├── categories.py               # Shared cloud-service categorization
├── cost_optimizer.py           # Interactive menu and pipeline orchestration
├── llm_client.py               # Groq JSON requests, validation, and retry
├── profile_extractor.py        # Project profile extraction
├── prompts.py                  # LLM prompts
├── report_html.py              # Self-contained HTML report exporter
├── schemas.py                  # JSON Schemas
├── requirements.txt
├── .env.example
├── tests/                      # Unit and marked integration tests
├── samples/
│   ├── ecommerce/
│   └── food_delivery/
└── output/                     # Exported JSON and HTML reports (gitignored)
```

## Design decisions

- **Arithmetic stays in Python.** The LLM supplies structured project data,
  synthetic billing, and recommendation text; application code calculates
  totals, budget variance, rankings, and savings summaries.
- **Savings are post-processed.** Recommendation savings are clamped to
  non-negative values and the current service cost; aggregate savings are
  scaled if they would exceed the total monthly bill.
- **JSON Schema validation** checks LLM responses and persisted reports.
- **Stricter retries** correct invalid JSON, schema responses, or generated
  data that fails application-level checks.
- **Atomic writes** use a temporary file followed by replacement so failed
  writes do not leave partial JSON or HTML output.
- **HTML export** escapes untrusted content and includes its styles inline.

## Bonus features

- Retry with a stricter, error-aware prompt.
- JSON Schema validation for generated data and reports.
- Self-contained HTML report export.

## Limitations

- Billing data is synthetic and should not be treated as actual cloud usage or
  provider pricing.
- Groq free-tier rate limits can delay or prevent API-backed pipeline runs.
- LLM-generated profiles, billing records, and recommendation wording can vary
  between runs.

## Running tests

Run the unit tests without live API calls:

```sh
pytest -m "not integration"
```

Integration tests are marked `integration` and require `GROQ_API_KEY`.

## Tools Used

- GitHub Copilot (AI-assisted development)
- Groq API with model `openai/gpt-oss-20b` (Hugging Face free tier was not
  usable)
- Python libraries: `groq`, `python-dotenv`, `jsonschema`, `pytest`
