import sys

import pandas as pd
import yaml

REQUIRED_COLUMNS = [
    "customerID", "gender", "SeniorCitizen", "Partner", "Dependents", "tenure",
    "PhoneService", "MultipleLines", "InternetService", "OnlineSecurity",
    "OnlineBackup", "DeviceProtection", "TechSupport", "StreamingTV",
    "StreamingMovies", "Contract", "PaperlessBilling", "PaymentMethod",
    "MonthlyCharges", "TotalCharges", "Churn",
]


class DataValidationError(Exception):
    pass


def validate_data(df):
    """Return a list of problems found in the raw data (empty list = all good)."""
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        return [f"Missing columns: {missing}"]

    errors = []

    if len(df) < 1000:
        errors.append(f"Too few rows: {len(df)} (expected at least 1000)")

    if df["customerID"].duplicated().any():
        errors.append("Duplicate customerID values found")

    if not set(df["Churn"].dropna().unique()) <= {"Yes", "No"}:
        errors.append("Churn must only contain 'Yes' or 'No'")

    churn_rate = (df["Churn"] == "Yes").mean()
    if not 0.10 <= churn_rate <= 0.50:
        errors.append(f"Churn rate {churn_rate:.2%} is outside the expected 10-50% range")

    if df["tenure"].isna().any() or not df["tenure"].between(0, 100).all():
        errors.append("tenure must be between 0 and 100 with no missing values")

    monthly = pd.to_numeric(df["MonthlyCharges"], errors="coerce")
    if monthly.isna().any() or not monthly.between(0, 200).all():
        errors.append("MonthlyCharges must be numeric and between 0 and 200")

    total = pd.to_numeric(df["TotalCharges"], errors="coerce")
    if total.isna().mean() > 0.01:
        errors.append("More than 1% of TotalCharges values are missing or invalid")

    if not set(df["Contract"].dropna().unique()) <= {
        "Month-to-month", "One year", "Two year"
    }:
        errors.append("Unexpected values in Contract")

    return errors


def check_data(df):
    errors = validate_data(df)
    if errors:
        raise DataValidationError("; ".join(errors))


if __name__ == "__main__":
    with open("params.yaml") as f:
        path = yaml.safe_load(f)["data"]["path"]
    problems = validate_data(pd.read_csv(path))
    if problems:
        print("Data validation FAILED:")
        for p in problems:
            print(" -", p)
        sys.exit(1)
    print("Data validation passed")