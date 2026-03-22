"""Generates model cards in markdown format.

Model cards document model details, intended use, training data,
evaluation results, fairness metrics, and known limitations,
following the Model Cards for Model Reporting framework (Mitchell et al., 2019).
"""

import json
from datetime import datetime
from typing import Dict, List, Optional
from .fairness_audit import FairnessFinding


class ModelCardGenerator:
    """Generates a structured model card from audit results."""

    def __init__(self, model_name: str, model_version: str,
                 model_type: str, intended_use: str):
        self.model_name = model_name
        self.model_version = model_version
        self.model_type = model_type
        self.intended_use = intended_use
        self.generated_at = datetime.now().isoformat()

    def generate(self, training_summary: Dict, eval_metrics: Dict,
                 findings: List[FairnessFinding],
                 limitations: Optional[List[str]] = None) -> str:
        """Generate a complete model card as markdown."""

        sections = []

        # Header
        sections.append(f"# Model Card: {self.model_name}\n")
        sections.append(f"**Generated:** {self.generated_at}\n")

        # Model Details
        sections.append("## Model Details\n")
        sections.append(f"| Field | Value |")
        sections.append(f"|-------|-------|")
        sections.append(f"| Model Name | {self.model_name} |")
        sections.append(f"| Version | {self.model_version} |")
        sections.append(f"| Type | {self.model_type} |")
        sections.append(f"| Intended Use | {self.intended_use} |")
        sections.append("")

        # Training Data
        sections.append("## Training Data\n")
        sections.append(f"| Property | Value |")
        sections.append(f"|----------|-------|")
        for key, val in training_summary.items():
            sections.append(f"| {key} | {val} |")
        sections.append("")

        # Evaluation Metrics
        sections.append("## Evaluation Results\n")
        sections.append(f"| Metric | Value |")
        sections.append(f"|--------|-------|")
        for metric, val in eval_metrics.items():
            if isinstance(val, float):
                sections.append(f"| {metric} | {val:.4f} |")
            else:
                sections.append(f"| {metric} | {val} |")
        sections.append("")

        # Fairness Assessment
        sections.append("## Fairness Assessment\n")
        if not findings:
            sections.append("No fairness concerns identified.\n")
        else:
            severity_order = {"critical": 0, "high": 1, "medium": 2, "low": 3}
            sorted_findings = sorted(
                findings, key=lambda f: severity_order.get(f.severity, 4))

            sections.append(
                f"**{len(findings)} finding(s)** identified across "
                f"protected attributes.\n")

            sections.append(
                "| ID | Attribute | Metric | Groups | Disparity | Severity |")
            sections.append(
                "|----|-----------|--------|--------|-----------|----------|")

            for f in sorted_findings:
                groups = f"{f.unprivileged_group} vs {f.privileged_group}"
                sections.append(
                    f"| {f.finding_id} | {f.protected_attribute} | "
                    f"{f.metric_name} | {groups} | {f.disparity:.3f} | "
                    f"**{f.severity.upper()}** |"
                )
            sections.append("")

            # Detailed findings
            sections.append("### Detailed Findings\n")
            for f in sorted_findings:
                sections.append(f"#### {f.finding_id}: {f.metric_name}\n")
                sections.append(f"- **Attribute:** {f.protected_attribute}")
                sections.append(
                    f"- **Groups:** {f.unprivileged_group} vs "
                    f"{f.privileged_group}")
                sections.append(f"- **Severity:** {f.severity.upper()}")
                sections.append(f"- **Description:** {f.description}")
                sections.append(
                    f"- **Recommendation:** {f.recommendation}\n")

        # Limitations
        sections.append("## Limitations & Risks\n")
        default_limitations = [
            "Model performance may degrade on populations not represented "
            "in training data.",
            "Fairness metrics are computed on available protected attributes "
            "only; intersectional bias may exist.",
            "Model should not be used as the sole basis for decisions "
            "affecting individuals.",
        ]
        for lim in (limitations or default_limitations):
            sections.append(f"- {lim}")
        sections.append("")

        # Ethical Considerations
        sections.append("## Ethical Considerations\n")
        sections.append(
            "This model operates in a domain where predictions can "
            "materially affect individuals. Decisions informed by this "
            "model should include human oversight and be subject to "
            "regular fairness audits.\n"
        )

        return "\n".join(sections)

    def save(self, filepath: str, content: str):
        """Write model card to file."""
        with open(filepath, "w") as f:
            f.write(content)
