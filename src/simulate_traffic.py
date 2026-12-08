import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src.train import load_data, load_params


def sample_customers(reference, n, seed=0):
    """Draw n customers from the training data, like normal incoming traffic."""
    df = reference.sample(n=n, replace=True, random_state=seed).reset_index(drop=True)
    df["TotalCharges"] = df["TotalCharges"].fillna(df["tenure"] * df["MonthlyCharges"])
    return df


def apply_drift(df, seed=0):
    """Turn normal traffic into a wave of new, short-tenure, month-to-month fiber customers."""
    rng = np.random.default_rng(seed)
    out = df.copy()
    n = len(out)
    out["tenure"] = rng.integers(0, 8, n)
    out["MonthlyCharges"] = (out["MonthlyCharges"] * 1.35 + 5).clip(18, 190).round(2)
    out["TotalCharges"] = (out["tenure"] * out["MonthlyCharges"]).round(2)
    out["Contract"] = rng.choice(
        ["Month-to-month", "One year", "Two year"], size=n, p=[0.90, 0.07, 0.03]
    )
    out["InternetService"] = rng.choice(
        ["Fiber optic", "DSL", "No"], size=n, p=[0.80, 0.15, 0.05]
    )
    out["PaymentMethod"] = rng.choice(
        [
            "Electronic check",
            "Mailed check",
            "Bank transfer (automatic)",
            "Credit card (automatic)",
        ],
        size=n,
        p=[0.70, 0.10, 0.10, 0.10],
    )
    out["PaperlessBilling"] = rng.choice(["Yes", "No"], size=n, p=[0.90, 0.10])
    return out


def main():
    parser = argparse.ArgumentParser(description="Simulate prediction traffic")
    parser.add_argument("--n", type=int, default=300, help="number of customers")
    parser.add_argument("--drift", action="store_true", help="simulate drifted traffic")
    parser.add_argument("--reset", action="store_true", help="clear the old log first")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    params = load_params()
    cfg = params["monitoring"]
    reference = load_data(params["data"]["path"]).drop(columns=["Churn"])

    customers = sample_customers(reference, args.n, args.seed)
    if args.drift:
        customers = apply_drift(customers, args.seed)

    model_dir = Path("model")
    model = joblib.load(model_dir / "model.joblib")
    meta_path = model_dir / "metadata.json"
    version = "unknown"
    if meta_path.exists():
        version = str(json.loads(meta_path.read_text()).get("version", "unknown"))

    probs = model.predict_proba(customers)[:, 1]
    rows = customers.copy()
    rows.insert(0, "timestamp", datetime.now(timezone.utc).isoformat())
    rows["probability"] = probs.round(4)
    rows["prediction"] = (probs >= 0.5).astype(int)
    rows["model_version"] = version

    path = Path(cfg["prediction_log"])
    path.parent.mkdir(parents=True, exist_ok=True)
    if args.reset and path.exists():
        path.unlink()
    rows.to_csv(path, mode="a", header=not path.exists(), index=False)

    label = "drifted" if args.drift else "normal"
    print(f"Wrote {len(rows)} {label} predictions to {path}")


if __name__ == "__main__":
    main()