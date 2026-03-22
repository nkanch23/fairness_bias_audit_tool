"""Risk report generation aligned with NIST AI RMF.

Generates structured risk documentation in both markdown and JSON formats,
mapping findings to NIST AI RMF categories (MAP, MEASURE, MANAGE, GOVERN).
"""

import json
from datetime import datetime
from typing import Dict, List
from .fairness_audit import FairnessFinding


# Mapping of fairness metrics to NIST AI RMF functions
NIST_MAPPING = {
    "Disparate Impact Ratio": {
        "function": "MEASURE",
        "category": "MEASURE 2.11",
        "description": "Fairness and bias are evaluated and results documented.",
    },
    "Statistical Parity Difference": {
        "function": "MEASURE",
        "category": "MEASURE 2.11",
        "description": "Fairness and bias are evaluated and results documented.",
    },
    "Equalized Odds Difference": {
        "function": "MEASURE",
        "category": "MEASURE 2.6",
        "description": "AI system performance is evaluated for reliability "
                        "and validity across demographic groups.",
    },
    "Predictive Parity Difference": {
        "function": "MEASURE",
        "category": "MEASURE 2.6",
        "description": "AI system performance is evaluated for reliability "
                        "and validity across demographic groups.",
    },
}


class RiskReportGenerator:
    """Generates risk reports from fairness audit findings."""

    def __init__(self, model_name: str, auditor_name: str = "Automated Audit"):
        self.model_name = model_name
        self.auditor_name = auditor_name
        self.generated_at = datetime.now().isoformat()

    def _finding_to_risk_entry(self, finding: FairnessFinding) -> Dict:
        """Convert a fairness finding to a structured risk entry."""
        nist_info = NIST_MAPPING.get(finding.metric_name, {
            "function": "MEASURE",
            "category": "General",
            "description": "Fairness evaluation finding.",
        })

        return {
            "risk_id": finding.finding_id,
            "timestamp": self.generated_at,
            "category": "Bias & Fairness",
            "subcategory": finding.metric_name,
            "protected_attribute": finding.protected_attribute,
            "groups_compared": (
                f"{finding.unprivileged_group} vs {finding.privileged_group}"
            ),
            "severity": finding.severity,
            "metric_value": finding.disparity,
            "privileged_group_rate": finding.privileged_value,
            "unprivileged_group_rate": finding.unprivileged_value,
            "description": finding.description,
            "evidence": (
                f"Privileged group ({finding.privileged_group}): "
                f"{finding.privileged_value:.4f}, "
                f"Unprivileged group ({finding.unprivileged_group}): "
                f"{finding.unprivileged_value:.4f}"
            ),
            "recommendation": finding.recommendation,
            "nist_ai_rmf": nist_info,
            "remediation_status": "open",
        }

    def generate_json_report(self, findings: List[FairnessFinding]) -> Dict:
        """Generate a structured JSON risk report."""
        risk_entries = [self._finding_to_risk_entry(f) for f in findings]

        severity_counts = {"critical": 0, "high": 0, "medium": 0, "low": 0}
        for entry in risk_entries:
            severity_counts[entry["severity"]] += 1

        report = {
            "report_metadata": {
                "title": f"AI Fairness Risk Assessment - {self.model_name}",
                "model_name": self.model_name,
                "generated_at": self.generated_at,
                "auditor": self.auditor_name,
                "framework": "NIST AI Risk Management Framework (AI RMF 1.0)",
            },
            "executive_summary": {
                "total_findings": len(risk_entries),
                "severity_distribution": severity_counts,
                "overall_risk_level": self._overall_risk(severity_counts),
                "recommendation": self._overall_recommendation(
                    severity_counts),
            },
            "findings": risk_entries,
        }
        return report

    def generate_markdown_report(self, findings: List[FairnessFinding]) -> str:
        """Generate a human-readable markdown risk report."""
        json_report = self.generate_json_report(findings)
        meta = json_report["report_metadata"]
        summary = json_report["executive_summary"]

        lines = []
        lines.append(f"# {meta['title']}\n")
        lines.append(f"**Generated:** {meta['generated_at']}  ")
        lines.append(f"**Auditor:** {meta['auditor']}  ")
        lines.append(f"**Framework:** {meta['framework']}\n")

        lines.append("---\n")
        lines.append("## Executive Summary\n")
        lines.append(
            f"- **Total Findings:** {summary['total_findings']}")
        lines.append(
            f"- **Overall Risk Level:** "
            f"**{summary['overall_risk_level'].upper()}**")

        dist = summary["severity_distribution"]
        lines.append(
            f"- Critical: {dist['critical']} | High: {dist['high']} | "
            f"Medium: {dist['medium']} | Low: {dist['low']}")
        lines.append(f"\n**Recommendation:** {summary['recommendation']}\n")

        lines.append("---\n")
        lines.append("## Detailed Findings\n")

        severity_order = {"critical": 0, "high": 1, "medium": 2, "low": 3}
        sorted_entries = sorted(
            json_report["findings"],
            key=lambda e: severity_order.get(e["severity"], 4))

        for entry in sorted_entries:
            lines.append(
                f"### {entry['risk_id']}: {entry['subcategory']}\n")
            lines.append(f"- **Severity:** {entry['severity'].upper()}")
            lines.append(f"- **Category:** {entry['category']}")
            lines.append(
                f"- **Protected Attribute:** "
                f"{entry['protected_attribute']}")
            lines.append(f"- **Groups:** {entry['groups_compared']}")
            lines.append(f"- **Description:** {entry['description']}")
            lines.append(f"- **Evidence:** {entry['evidence']}")
            lines.append(
                f"- **NIST AI RMF:** {entry['nist_ai_rmf']['category']} "
                f"- {entry['nist_ai_rmf']['description']}")
            lines.append(
                f"- **Recommendation:** {entry['recommendation']}")
            lines.append(
                f"- **Remediation Status:** {entry['remediation_status']}\n")

        lines.append("---\n")
        lines.append("## NIST AI RMF Alignment\n")
        lines.append(
            "This assessment aligns with the NIST AI Risk Management "
            "Framework (AI RMF 1.0), specifically:\n")
        lines.append(
            "- **GOVERN:** Establishes accountability for fairness "
            "evaluation as part of AI governance.")
        lines.append(
            "- **MAP:** Identifies populations affected by the AI system "
            "and relevant fairness concerns.")
        lines.append(
            "- **MEASURE:** Quantifies bias using established statistical "
            "metrics across protected attributes.")
        lines.append(
            "- **MANAGE:** Provides actionable remediation recommendations "
            "to address identified risks.\n")

        return "\n".join(lines)

    def _overall_risk(self, severity_counts: Dict) -> str:
        if severity_counts["critical"] > 0:
            return "critical"
        elif severity_counts["high"] > 0:
            return "high"
        elif severity_counts["medium"] > 0:
            return "medium"
        return "low"

    def _overall_recommendation(self, severity_counts: Dict) -> str:
        if severity_counts["critical"] > 0:
            return (
                "Critical fairness violations detected. Model should NOT "
                "be deployed without bias mitigation. Immediate remediation "
                "required before production use."
            )
        elif severity_counts["high"] > 0:
            return (
                "High-severity fairness concerns identified. Deployment "
                "should be conditional on implementing recommended "
                "mitigations and re-evaluation."
            )
        elif severity_counts["medium"] > 0:
            return (
                "Moderate fairness concerns noted. Model may proceed to "
                "deployment with documented risk acceptance and ongoing "
                "monitoring plan."
            )
        return "No significant fairness concerns. Model is suitable for deployment."

    def save_json(self, filepath: str, findings: List[FairnessFinding]):
        report = self.generate_json_report(findings)
        with open(filepath, "w") as f:
            json.dump(report, f, indent=2)

    def save_markdown(self, filepath: str, findings: List[FairnessFinding]):
        content = self.generate_markdown_report(findings)
        with open(filepath, "w") as f:
            f.write(content)
