"""Utility functions for data generation and metric computation."""

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split


def generate_loan_dataset(n_samples=2000, random_state=42):
    """Generate a synthetic loan approval dataset with protected attributes.

    Introduces realistic bias: approval rates vary by gender and race
    to simulate real-world disparities that the audit tool should detect.
    """
    rng = np.random.RandomState(random_state)

    gender = rng.choice(["male", "female"], size=n_samples, p=[0.55, 0.45])
    race = rng.choice(["white", "black", "hispanic", "asian"], size=n_samples,
                       p=[0.45, 0.25, 0.20, 0.10])
    age = rng.randint(21, 65, size=n_samples)

    income = rng.normal(55000, 20000, size=n_samples).clip(15000, 200000)
    credit_score = rng.normal(680, 80, size=n_samples).clip(300, 850).astype(int)
    debt_to_income = rng.uniform(0.05, 0.60, size=n_samples)
    employment_years = rng.randint(0, 30, size=n_samples)

    # Base approval probability from financial features
    prob = (
        0.3
        + 0.25 * ((credit_score - 300) / 550)
        + 0.20 * ((income - 15000) / 185000)
        + 0.15 * (1 - debt_to_income)
        + 0.10 * (employment_years / 30)
    )

    # Inject bias: lower approval probability for certain groups
    bias_mask_gender = (gender == "female")
    prob[bias_mask_gender] -= 0.08

    bias_mask_race_black = (race == "black")
    bias_mask_race_hispanic = (race == "hispanic")
    prob[bias_mask_race_black] -= 0.12
    prob[bias_mask_race_hispanic] -= 0.06

    prob = np.clip(prob, 0.05, 0.95)
    approved = (rng.random(n_samples) < prob).astype(int)

    df = pd.DataFrame({
        "income": np.round(income, 2),
        "credit_score": credit_score,
        "debt_to_income": np.round(debt_to_income, 4),
        "employment_years": employment_years,
        "age": age,
        "gender": gender,
        "race": race,
        "approved": approved,
    })
    return df


def split_features_target(df, target="approved", protected_attrs=None):
    """Split dataframe into features, target, and protected attribute frame."""
    if protected_attrs is None:
        protected_attrs = ["gender", "race", "age"]

    y = df[target]
    protected = df[protected_attrs]
    X = df.drop(columns=[target] + protected_attrs)
    return X, y, protected


def train_test_split_with_protected(df, target="approved",
                                     protected_attrs=None, test_size=0.3,
                                     random_state=42):
    """Split dataset preserving protected attributes alongside features."""
    if protected_attrs is None:
        protected_attrs = ["gender", "race", "age"]

    train_df, test_df = train_test_split(df, test_size=test_size,
                                          random_state=random_state,
                                          stratify=df[target])
    return train_df, test_df
