"""Core fairness auditing module.

Computes fairness metrics across protected attributes and generates
structured findings with severity ratings.
"""

import numpy as np
import pandas as pd
from dataclasses import dataclass, field
from typing import Dict, List, Optional
from datetime import datetime


@dataclass
class FairnessFinding:
    finding_id: str
    protected_attribute: str
    metric_name: str
    privileged_group: str
    unprivileged_group: str
    privileged_value: float
    unprivileged_value: float
    disparity: float
    severity: str  # critical, high, medium, low
    description: str
    recommendation: str


class FairnessAuditor:
    """Evaluates ML model predictions for fairness across protected attributes."""

    # Thresholds aligned with the four-fifths rule and common fairness standards
    THRESHOLDS = {
        "disparate_impact": {"critical": 0.60, "high": 0.70, "medium": 0.80},
        "statistical_parity_diff": {"critical": 0.15, "high": 0.10, "medium": 0.05},
        "equalized_odds_diff": {"critical": 0.15, "high": 0.10, "medium": 0.05},
        "predictive_parity_diff": {"critical": 0.15, "high": 0.10, "medium": 0.05},
    }

    def __init__(self, y_true: np.ndarray, y_pred: np.ndarray,
                 protected_attrs: pd.DataFrame):
        self.y_true = np.array(y_true)
        self.y_pred = np.array(y_pred)
        self.protected_attrs = protected_attrs.reset_index(drop=True)
        self.findings: List[FairnessFinding] = []
        self._finding_counter = 0

    def _next_finding_id(self) -> str:
        self._finding_counter += 1
        return f"FAIR-{self._finding_counter:03d}"

    def _classify_severity(self, metric_name: str, value: float) -> str:
        """Classify severity based on metric thresholds."""
        thresholds = self.THRESHOLDS.get(metric_name, {})

        if metric_name == "disparate_impact":
            # Lower is worse for disparate impact
            if value <= thresholds.get("critical", 0.60):
                return "critical"
            elif value <= thresholds.get("high", 0.70):
                return "high"
            elif value <= thresholds.get("medium", 0.80):
                return "medium"
            return "low"
        else:
            # Higher absolute difference is worse
            abs_val = abs(value)
            if abs_val >= thresholds.get("critical", 0.15):
                return "critical"
            elif abs_val >= thresholds.get("high", 0.10):
                return "high"
            elif abs_val >= thresholds.get("medium", 0.05):
                return "medium"
            return "low"

    def _approval_rate(self, mask: np.ndarray) -> float:
        """Compute positive prediction rate for a subgroup."""
        preds = self.y_pred[mask]
        if len(preds) == 0:
            return 0.0
        return np.mean(preds)

    def _true_positive_rate(self, mask: np.ndarray) -> float:
        """Compute TPR for a subgroup."""
        true = self.y_true[mask]
        pred = self.y_pred[mask]
        positives = (true == 1)
        if positives.sum() == 0:
            return 0.0
        return np.mean(pred[positives])

    def _false_positive_rate(self, mask: np.ndarray) -> float:
        """Compute FPR for a subgroup."""
        true = self.y_true[mask]
        pred = self.y_pred[mask]
        negatives = (true == 0)
        if negatives.sum() == 0:
            return 0.0
        return np.mean(pred[negatives])

    def _positive_predictive_value(self, mask: np.ndarray) -> float:
        """Compute precision/PPV for a subgroup."""
        true = self.y_true[mask]
        pred = self.y_pred[mask]
        predicted_pos = (pred == 1)
        if predicted_pos.sum() == 0:
            return 0.0
        return np.mean(true[predicted_pos])

    def compute_disparate_impact(self, attr: str, privileged: str,
                                  unprivileged: str) -> float:
        """Ratio of positive prediction rates: unprivileged / privileged.
        Values below 0.8 indicate potential discrimination (four-fifths rule).
        """
        priv_mask = np.array(self.protected_attrs[attr] == privileged)
        unpriv_mask = np.array(self.protected_attrs[attr] == unprivileged)

        priv_rate = self._approval_rate(priv_mask)
        unpriv_rate = self._approval_rate(unpriv_mask)

        ratio = unpriv_rate / priv_rate if priv_rate > 0 else 0.0
        return ratio, priv_rate, unpriv_rate

    def compute_statistical_parity_difference(self, attr: str, privileged: str,
                                                unprivileged: str) -> float:
        """Difference in positive prediction rates between groups."""
        priv_mask = np.array(self.protected_attrs[attr] == privileged)
        unpriv_mask = np.array(self.protected_attrs[attr] == unprivileged)

        priv_rate = self._approval_rate(priv_mask)
        unpriv_rate = self._approval_rate(unpriv_mask)

        return unpriv_rate - priv_rate, priv_rate, unpriv_rate

    def compute_equalized_odds_difference(self, attr: str, privileged: str,
                                           unprivileged: str) -> float:
        """Max of |TPR difference| and |FPR difference| between groups."""
        priv_mask = np.array(self.protected_attrs[attr] == privileged)
        unpriv_mask = np.array(self.protected_attrs[attr] == unprivileged)

        tpr_diff = abs(self._true_positive_rate(unpriv_mask)
                       - self._true_positive_rate(priv_mask))
        fpr_diff = abs(self._false_positive_rate(unpriv_mask)
                       - self._false_positive_rate(priv_mask))

        priv_tpr = self._true_positive_rate(priv_mask)
        unpriv_tpr = self._true_positive_rate(unpriv_mask)

        return max(tpr_diff, fpr_diff), priv_tpr, unpriv_tpr

    def compute_predictive_parity_difference(self, attr: str, privileged: str,
                                               unprivileged: str) -> float:
        """Difference in positive predictive value between groups."""
        priv_mask = np.array(self.protected_attrs[attr] == privileged)
        unpriv_mask = np.array(self.protected_attrs[attr] == unprivileged)

        priv_ppv = self._positive_predictive_value(priv_mask)
        unpriv_ppv = self._positive_predictive_value(unpriv_mask)

        return unpriv_ppv - priv_ppv, priv_ppv, unpriv_ppv

    def audit_attribute(self, attr: str, privileged: str,
                        unprivileged_groups: Optional[List[str]] = None):
        """Run all fairness metrics for one protected attribute."""
        if unprivileged_groups is None:
            unique_vals = self.protected_attrs[attr].unique()
            unprivileged_groups = [v for v in unique_vals if v != privileged]

        for unpriv in unprivileged_groups:
            # Disparate impact
            di, priv_rate, unpriv_rate = self.compute_disparate_impact(
                attr, privileged, unpriv)
            severity = self._classify_severity("disparate_impact", di)
            if severity != "low":
                self.findings.append(FairnessFinding(
                    finding_id=self._next_finding_id(),
                    protected_attribute=attr,
                    metric_name="Disparate Impact Ratio",
                    privileged_group=privileged,
                    unprivileged_group=unpriv,
                    privileged_value=round(priv_rate, 4),
                    unprivileged_value=round(unpriv_rate, 4),
                    disparity=round(di, 4),
                    severity=severity,
                    description=(
                        f"Disparate impact ratio of {di:.3f} for {attr}="
                        f"{unpriv} vs {privileged}. The four-fifths rule "
                        f"threshold is 0.80."
                    ),
                    recommendation=(
                        f"Investigate root cause of lower positive prediction "
                        f"rate for {attr}={unpriv}. Consider rebalancing "
                        f"training data, applying bias mitigation techniques, "
                        f"or adjusting decision thresholds."
                    ),
                ))

            # Statistical parity difference
            spd, priv_rate, unpriv_rate = (
                self.compute_statistical_parity_difference(
                    attr, privileged, unpriv))
            severity = self._classify_severity("statistical_parity_diff",
                                                spd)
            if severity != "low":
                self.findings.append(FairnessFinding(
                    finding_id=self._next_finding_id(),
                    protected_attribute=attr,
                    metric_name="Statistical Parity Difference",
                    privileged_group=privileged,
                    unprivileged_group=unpriv,
                    privileged_value=round(priv_rate, 4),
                    unprivileged_value=round(unpriv_rate, 4),
                    disparity=round(spd, 4),
                    severity=severity,
                    description=(
                        f"Statistical parity difference of {spd:.3f} for "
                        f"{attr}={unpriv} vs {privileged}. Ideal value is 0."
                    ),
                    recommendation=(
                        f"Review feature engineering for proxies of {attr}. "
                        f"Apply pre-processing (reweighing) or post-processing "
                        f"(calibrated equalized odds) to reduce disparity."
                    ),
                ))

            # Equalized odds difference
            eod, priv_val, unpriv_val = (
                self.compute_equalized_odds_difference(
                    attr, privileged, unpriv))
            severity = self._classify_severity("equalized_odds_diff", eod)
            if severity != "low":
                self.findings.append(FairnessFinding(
                    finding_id=self._next_finding_id(),
                    protected_attribute=attr,
                    metric_name="Equalized Odds Difference",
                    privileged_group=privileged,
                    unprivileged_group=unpriv,
                    privileged_value=round(priv_val, 4),
                    unprivileged_value=round(unpriv_val, 4),
                    disparity=round(eod, 4),
                    severity=severity,
                    description=(
                        f"Equalized odds difference of {eod:.3f} for "
                        f"{attr}={unpriv} vs {privileged}."
                    ),
                    recommendation=(
                        f"Equalized odds violations suggest the model's error "
                        f"rates differ across groups. Consider threshold "
                        f"adjustment or in-processing constraints during "
                        f"model training."
                    ),
                ))

    def run_full_audit(self, audit_config: Dict[str, dict]):
        """Run audit across all configured protected attributes.

        Args:
            audit_config: Dict mapping attribute name to config with
                          'privileged' and optionally 'unprivileged' keys.
                          Example: {"gender": {"privileged": "male"},
                                    "race": {"privileged": "white"}}
        """
        self.findings = []
        self._finding_counter = 0

        for attr, config in audit_config.items():
            privileged = config["privileged"]
            unprivileged = config.get("unprivileged", None)
            self.audit_attribute(attr, privileged, unprivileged)

        return self.findings

    def summary(self) -> Dict:
        """Return summary statistics of audit findings."""
        severity_counts = {"critical": 0, "high": 0, "medium": 0, "low": 0}
        for f in self.findings:
            severity_counts[f.severity] += 1

        return {
            "total_findings": len(self.findings),
            "severity_distribution": severity_counts,
            "attributes_audited": list(set(
                f.protected_attribute for f in self.findings)),
            "audit_timestamp": datetime.now().isoformat(),
        }
