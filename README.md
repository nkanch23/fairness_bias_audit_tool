# AI Fairness & Bias Audit Tool

A Python toolkit for evaluating machine learning models for demographic bias, fairness violations, and regulatory compliance across protected attributes. Generates model cards and structured risk documentation aligned with the NIST AI Risk Management Framework (AI RMF 1.0).

## Key Features

- **Fairness Metrics**: Computes disparate impact ratio, statistical parity difference, equalized odds difference, and predictive parity difference across protected attributes (gender, race, age, etc.)
- **Severity Classification**: Automatically rates findings as critical, high, medium, or low based on established thresholds (e.g., the four-fifths rule)
- **Model Card Generation**: Produces structured model cards documenting model details, evaluation results, fairness assessment, and limitations (following Mitchell et al., 2019)
- **Risk Reports**: Generates governance-ready risk documentation in both JSON and markdown, mapped to NIST AI RMF categories (GOVERN, MAP, MEASURE, MANAGE)
- **Actionable Recommendations**: Each finding includes specific remediation guidance

## Installation

```bash
pip install -r requirements.txt
```

## Quick Start

```bash
python demo.py
```

This runs an end-to-end demo that:
1. Generates a synthetic loan approval dataset with injected demographic bias
2. Trains a Gradient Boosting classifier
3. Runs a full fairness audit across gender and race
4. Generates a model card (`outputs/model_card.md`)
5. Generates a risk report (`outputs/risk_report.md` and `outputs/risk_report.json`)

## Usage

```python
from src.utils import generate_loan_dataset
from src.fairness_audit import FairnessAuditor
from src.risk_report import RiskReportGenerator

# After training your model and getting predictions...
auditor = FairnessAuditor(y_true, y_pred, protected_attributes_df)

findings = auditor.run_full_audit({
    "gender": {"privileged": "male"},
    "race": {"privileged": "white"},
})

summary = auditor.summary()
print(f"Total findings: {summary['total_findings']}")

# Generate governance reports
risk_gen = RiskReportGenerator(model_name="My Model")
risk_gen.save_markdown("risk_report.md", findings)
risk_gen.save_json("risk_report.json", findings)
```

## NIST AI RMF Alignment

This tool maps findings to the NIST AI Risk Management Framework:

| NIST Function | How This Tool Supports It |
|---------------|--------------------------|
| **GOVERN** | Establishes accountability through documented audit trails |
| **MAP** | Identifies affected populations and relevant fairness concerns |
| **MEASURE** | Quantifies bias using established statistical metrics |
| **MANAGE** | Provides actionable remediation recommendations per finding |

## Project Structure

```
├── demo.py                         # End-to-end demo
├── requirements.txt
├── src/
│   ├── fairness_audit.py           # Core auditing engine
│   ├── model_card_generator.py     # Model card generation
│   ├── risk_report.py              # Risk report generation (NIST-aligned)
│   └── utils.py                    # Data generation and helpers
├── tests/
│   └── test_fairness_audit.py      # Unit tests
└── outputs/                        # Generated reports (after running demo)
```

## Running Tests

```bash
pytest tests/ -v
```
