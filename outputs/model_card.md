# Model Card: Loan Approval Classifier

**Generated:** 2026-03-22T00:57:45.219629

## Model Details

| Field | Value |
|-------|-------|
| Model Name | Loan Approval Classifier |
| Version | 1.0.0 |
| Type | Gradient Boosting (scikit-learn) |
| Intended Use | Predict loan approval likelihood for applicant screening |

## Training Data

| Property | Value |
|----------|-------|
| Dataset | Synthetic Loan Approval Dataset |
| Training Samples | 2100 |
| Test Samples | 900 |
| Features | income, credit_score, debt_to_income, employment_years |
| Protected Attributes | gender, race, age |
| Positive Class Rate (Train) | 58.52% |

## Evaluation Results

| Metric | Value |
|--------|-------|
| Accuracy | 0.5678 |
| Precision | 0.6039 |
| Recall | 0.7609 |
| F1 Score | 0.6734 |

## Fairness Assessment

**4 finding(s)** identified across protected attributes.

| ID | Attribute | Metric | Groups | Disparity | Severity |
|----|-----------|--------|--------|-----------|----------|
| FAIR-001 | race | Equalized Odds Difference | hispanic vs white | 0.068 | **MEDIUM** |
| FAIR-002 | race | Equalized Odds Difference | black vs white | 0.066 | **MEDIUM** |
| FAIR-003 | race | Statistical Parity Difference | asian vs white | 0.069 | **MEDIUM** |
| FAIR-004 | race | Equalized Odds Difference | asian vs white | 0.081 | **MEDIUM** |

### Detailed Findings

#### FAIR-001: Equalized Odds Difference

- **Attribute:** race
- **Groups:** hispanic vs white
- **Severity:** MEDIUM
- **Description:** Equalized odds difference of 0.068 for race=hispanic vs white.
- **Recommendation:** Equalized odds violations suggest the model's error rates differ across groups. Consider threshold adjustment or in-processing constraints during model training.

#### FAIR-002: Equalized Odds Difference

- **Attribute:** race
- **Groups:** black vs white
- **Severity:** MEDIUM
- **Description:** Equalized odds difference of 0.066 for race=black vs white.
- **Recommendation:** Equalized odds violations suggest the model's error rates differ across groups. Consider threshold adjustment or in-processing constraints during model training.

#### FAIR-003: Statistical Parity Difference

- **Attribute:** race
- **Groups:** asian vs white
- **Severity:** MEDIUM
- **Description:** Statistical parity difference of 0.069 for race=asian vs white. Ideal value is 0.
- **Recommendation:** Review feature engineering for proxies of race. Apply pre-processing (reweighing) or post-processing (calibrated equalized odds) to reduce disparity.

#### FAIR-004: Equalized Odds Difference

- **Attribute:** race
- **Groups:** asian vs white
- **Severity:** MEDIUM
- **Description:** Equalized odds difference of 0.081 for race=asian vs white.
- **Recommendation:** Equalized odds violations suggest the model's error rates differ across groups. Consider threshold adjustment or in-processing constraints during model training.

## Limitations & Risks

- Model performance may degrade on populations not represented in training data.
- Fairness metrics are computed on available protected attributes only; intersectional bias may exist.
- Model should not be used as the sole basis for decisions affecting individuals.

## Ethical Considerations

This model operates in a domain where predictions can materially affect individuals. Decisions informed by this model should include human oversight and be subject to regular fairness audits.
