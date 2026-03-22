# AI Fairness Risk Assessment - Loan Approval Classifier

**Generated:** 2026-03-22T00:57:45.219873  
**Auditor:** Fairness Audit Tool v1.0  
**Framework:** NIST AI Risk Management Framework (AI RMF 1.0)

---

## Executive Summary

- **Total Findings:** 4
- **Overall Risk Level:** **MEDIUM**
- Critical: 0 | High: 0 | Medium: 4 | Low: 0

**Recommendation:** Moderate fairness concerns noted. Model may proceed to deployment with documented risk acceptance and ongoing monitoring plan.

---

## Detailed Findings

### FAIR-001: Equalized Odds Difference

- **Severity:** MEDIUM
- **Category:** Bias & Fairness
- **Protected Attribute:** race
- **Groups:** hispanic vs white
- **Description:** Equalized odds difference of 0.068 for race=hispanic vs white.
- **Evidence:** Privileged group (white): 0.7786, Unprivileged group (hispanic): 0.7111
- **NIST AI RMF:** MEASURE 2.6 - AI system performance is evaluated for reliability and validity across demographic groups.
- **Recommendation:** Equalized odds violations suggest the model's error rates differ across groups. Consider threshold adjustment or in-processing constraints during model training.
- **Remediation Status:** open

### FAIR-002: Equalized Odds Difference

- **Severity:** MEDIUM
- **Category:** Bias & Fairness
- **Protected Attribute:** race
- **Groups:** black vs white
- **Description:** Equalized odds difference of 0.066 for race=black vs white.
- **Evidence:** Privileged group (white): 0.7786, Unprivileged group (black): 0.7193
- **NIST AI RMF:** MEASURE 2.6 - AI system performance is evaluated for reliability and validity across demographic groups.
- **Recommendation:** Equalized odds violations suggest the model's error rates differ across groups. Consider threshold adjustment or in-processing constraints during model training.
- **Remediation Status:** open

### FAIR-003: Statistical Parity Difference

- **Severity:** MEDIUM
- **Category:** Bias & Fairness
- **Protected Attribute:** race
- **Groups:** asian vs white
- **Description:** Statistical parity difference of 0.069 for race=asian vs white. Ideal value is 0.
- **Evidence:** Privileged group (white): 0.7394, Unprivileged group (asian): 0.8085
- **NIST AI RMF:** MEASURE 2.11 - Fairness and bias are evaluated and results documented.
- **Recommendation:** Review feature engineering for proxies of race. Apply pre-processing (reweighing) or post-processing (calibrated equalized odds) to reduce disparity.
- **Remediation Status:** open

### FAIR-004: Equalized Odds Difference

- **Severity:** MEDIUM
- **Category:** Bias & Fairness
- **Protected Attribute:** race
- **Groups:** asian vs white
- **Description:** Equalized odds difference of 0.081 for race=asian vs white.
- **Evidence:** Privileged group (white): 0.7786, Unprivileged group (asian): 0.8361
- **NIST AI RMF:** MEASURE 2.6 - AI system performance is evaluated for reliability and validity across demographic groups.
- **Recommendation:** Equalized odds violations suggest the model's error rates differ across groups. Consider threshold adjustment or in-processing constraints during model training.
- **Remediation Status:** open

---

## NIST AI RMF Alignment

This assessment aligns with the NIST AI Risk Management Framework (AI RMF 1.0), specifically:

- **GOVERN:** Establishes accountability for fairness evaluation as part of AI governance.
- **MAP:** Identifies populations affected by the AI system and relevant fairness concerns.
- **MEASURE:** Quantifies bias using established statistical metrics across protected attributes.
- **MANAGE:** Provides actionable remediation recommendations to address identified risks.
