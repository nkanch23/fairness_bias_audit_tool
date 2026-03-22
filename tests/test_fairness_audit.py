"""Unit tests for the fairness auditing module."""

import numpy as np
import pandas as pd
import pytest
from src.fairness_audit import FairnessAuditor


def make_simple_data():
    """Create a small dataset with known bias for deterministic testing."""
    # 10 people: 5 male, 5 female
    # Males approved at 80%, females at 40% -> clear bias
    y_true = np.array([1, 1, 1, 1, 0, 1, 1, 0, 0, 0])
    y_pred = np.array([1, 1, 1, 1, 0, 1, 1, 0, 0, 0])
    protected = pd.DataFrame({
        "gender": ["male"] * 5 + ["female"] * 5,
    })
    return y_true, y_pred, protected


def make_fair_data():
    """Create a dataset with no bias."""
    y_true = np.array([1, 1, 0, 0, 1, 1, 0, 0])
    y_pred = np.array([1, 1, 0, 0, 1, 1, 0, 0])
    protected = pd.DataFrame({
        "gender": ["male"] * 4 + ["female"] * 4,
    })
    return y_true, y_pred, protected


class TestDisparateImpact:
    def test_biased_data_below_threshold(self):
        y_true, y_pred, protected = make_simple_data()
        auditor = FairnessAuditor(y_true, y_pred, protected)

        di, priv_rate, unpriv_rate = auditor.compute_disparate_impact(
            "gender", "male", "female")

        assert priv_rate == 0.8
        assert unpriv_rate == 0.4
        assert di == 0.5  # 0.4 / 0.8
        assert di < 0.8  # Violates four-fifths rule

    def test_fair_data_above_threshold(self):
        y_true, y_pred, protected = make_fair_data()
        auditor = FairnessAuditor(y_true, y_pred, protected)

        di, _, _ = auditor.compute_disparate_impact(
            "gender", "male", "female")

        assert di == 1.0  # Equal rates


class TestStatisticalParity:
    def test_biased_data(self):
        y_true, y_pred, protected = make_simple_data()
        auditor = FairnessAuditor(y_true, y_pred, protected)

        spd, _, _ = auditor.compute_statistical_parity_difference(
            "gender", "male", "female")

        assert spd == pytest.approx(-0.4)  # 0.4 - 0.8

    def test_fair_data(self):
        y_true, y_pred, protected = make_fair_data()
        auditor = FairnessAuditor(y_true, y_pred, protected)

        spd, _, _ = auditor.compute_statistical_parity_difference(
            "gender", "male", "female")

        assert spd == pytest.approx(0.0)


class TestFullAudit:
    def test_finds_bias(self):
        y_true, y_pred, protected = make_simple_data()
        auditor = FairnessAuditor(y_true, y_pred, protected)

        findings = auditor.run_full_audit({
            "gender": {"privileged": "male"}
        })

        assert len(findings) > 0
        severities = {f.severity for f in findings}
        assert "critical" in severities or "high" in severities

    def test_no_findings_on_fair_data(self):
        y_true, y_pred, protected = make_fair_data()
        auditor = FairnessAuditor(y_true, y_pred, protected)

        findings = auditor.run_full_audit({
            "gender": {"privileged": "male"}
        })

        # Fair data should produce no findings (or only low severity)
        non_low = [f for f in findings if f.severity != "low"]
        assert len(non_low) == 0

    def test_summary_structure(self):
        y_true, y_pred, protected = make_simple_data()
        auditor = FairnessAuditor(y_true, y_pred, protected)
        auditor.run_full_audit({"gender": {"privileged": "male"}})
        summary = auditor.summary()

        assert "total_findings" in summary
        assert "severity_distribution" in summary
        assert "audit_timestamp" in summary


class TestSeverityClassification:
    def test_critical_disparate_impact(self):
        auditor = FairnessAuditor(np.array([0]), np.array([0]),
                                   pd.DataFrame({"a": [0]}))
        assert auditor._classify_severity("disparate_impact", 0.50) == "critical"

    def test_high_disparate_impact(self):
        auditor = FairnessAuditor(np.array([0]), np.array([0]),
                                   pd.DataFrame({"a": [0]}))
        assert auditor._classify_severity("disparate_impact", 0.65) == "high"

    def test_medium_disparate_impact(self):
        auditor = FairnessAuditor(np.array([0]), np.array([0]),
                                   pd.DataFrame({"a": [0]}))
        assert auditor._classify_severity("disparate_impact", 0.75) == "medium"

    def test_low_disparate_impact(self):
        auditor = FairnessAuditor(np.array([0]), np.array([0]),
                                   pd.DataFrame({"a": [0]}))
        assert auditor._classify_severity("disparate_impact", 0.90) == "low"
