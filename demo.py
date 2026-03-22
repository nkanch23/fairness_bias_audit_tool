"""End-to-end demo: generate data, train model, run fairness audit, produce reports."""

import os
import numpy as np
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

from src.utils import generate_loan_dataset, train_test_split_with_protected
from src.fairness_audit import FairnessAuditor
from src.model_card_generator import ModelCardGenerator
from src.risk_report import RiskReportGenerator


def main():
    print("=" * 70)
    print("  AI Fairness & Bias Audit Tool - Demo")
    print("=" * 70)

    # 1. Generate synthetic loan approval dataset
    print("\n[1/5] Generating synthetic loan approval dataset...")
    df = generate_loan_dataset(n_samples=3000, random_state=42)
    print(f"  Dataset: {len(df)} samples")
    print(f"  Approval rate: {df['approved'].mean():.2%}")
    print(f"  Gender distribution: "
          f"{dict(df['gender'].value_counts())}")
    print(f"  Race distribution: "
          f"{dict(df['race'].value_counts())}")

    # 2. Train a classifier
    print("\n[2/5] Training Gradient Boosting classifier...")
    protected_attrs = ["gender", "race", "age"]
    train_df, test_df = train_test_split_with_protected(
        df, protected_attrs=protected_attrs)

    feature_cols = ["income", "credit_score", "debt_to_income",
                    "employment_years"]
    X_train = train_df[feature_cols]
    y_train = train_df["approved"]
    X_test = test_df[feature_cols]
    y_test = test_df["approved"]

    model = GradientBoostingClassifier(
        n_estimators=100, max_depth=4, random_state=42)
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred)
    rec = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    print(f"  Accuracy: {acc:.4f}")
    print(f"  Precision: {prec:.4f}")
    print(f"  Recall: {rec:.4f}")
    print(f"  F1 Score: {f1:.4f}")

    # 3. Run fairness audit
    print("\n[3/5] Running fairness audit across protected attributes...")
    protected_test = test_df[protected_attrs].reset_index(drop=True)
    auditor = FairnessAuditor(
        y_true=y_test.values,
        y_pred=y_pred,
        protected_attrs=protected_test
    )

    audit_config = {
        "gender": {"privileged": "male"},
        "race": {"privileged": "white"},
    }
    findings = auditor.run_full_audit(audit_config)
    summary = auditor.summary()

    print(f"  Total findings: {summary['total_findings']}")
    print(f"  Severity distribution: {summary['severity_distribution']}")
    print()

    for f in findings:
        print(f"  [{f.severity.upper():8s}] {f.finding_id}: "
              f"{f.metric_name} | {f.protected_attribute}="
              f"{f.unprivileged_group} vs {f.privileged_group} | "
              f"disparity={f.disparity:.3f}")

    # 4. Generate model card
    print("\n[4/5] Generating model card...")
    card_gen = ModelCardGenerator(
        model_name="Loan Approval Classifier",
        model_version="1.0.0",
        model_type="Gradient Boosting (scikit-learn)",
        intended_use="Predict loan approval likelihood for applicant screening"
    )

    training_summary = {
        "Dataset": "Synthetic Loan Approval Dataset",
        "Training Samples": len(train_df),
        "Test Samples": len(test_df),
        "Features": ", ".join(feature_cols),
        "Protected Attributes": ", ".join(protected_attrs),
        "Positive Class Rate (Train)": f"{y_train.mean():.2%}",
    }

    eval_metrics = {
        "Accuracy": acc,
        "Precision": prec,
        "Recall": rec,
        "F1 Score": f1,
    }

    model_card = card_gen.generate(training_summary, eval_metrics, findings)

    os.makedirs("outputs", exist_ok=True)
    card_gen.save("outputs/model_card.md", model_card)
    print("  Saved to outputs/model_card.md")

    # 5. Generate risk report
    print("\n[5/5] Generating risk report (NIST AI RMF aligned)...")
    risk_gen = RiskReportGenerator(
        model_name="Loan Approval Classifier",
        auditor_name="Fairness Audit Tool v1.0"
    )
    risk_gen.save_json("outputs/risk_report.json", findings)
    risk_gen.save_markdown("outputs/risk_report.md", findings)
    print("  Saved to outputs/risk_report.json")
    print("  Saved to outputs/risk_report.md")

    # Summary
    overall = "PASS" if summary["severity_distribution"]["critical"] == 0 \
        and summary["severity_distribution"]["high"] == 0 else "FAIL"

    print("\n" + "=" * 70)
    print(f"  AUDIT RESULT: {overall}")
    print(f"  {summary['total_findings']} finding(s) across "
          f"{len(summary['attributes_audited'])} protected attribute(s)")
    print("=" * 70)


if __name__ == "__main__":
    main()
