import argparse
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src.alerts import send_alert
from src.train import load_data, load_params

NUMERIC = {"tenure", "MonthlyCharges", "TotalCharges", "probability"}
EPS = 1e-4


def _numeric_proportions(reference, current, bins=10):
    ref = pd.to_numeric(reference, errors="coerce").dropna().to_numpy(dtype=float)
    cur = pd.to_numeric(current, errors="coerce").dropna().to_numpy(dtype=float)
    inner = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1)[1:-1]))
    k = len(inner) + 1
    ref_p = np.bincount(np.searchsorted(inner, ref, side="right"), minlength=k) / len(ref)
    cur_p = np.bincount(np.searchsorted(inner, cur, side="right"), minlength=k) / len(cur)
    return ref_p, cur_p


def _category_proportions(reference, current):
    categories = sorted(
        set(reference.dropna().unique()) | set(current.dropna().unique()), key=str
    )
    ref_p = reference.value_counts(normalize=True).reindex(categories, fill_value=0.0)
    cur_p = current.value_counts(normalize=True).reindex(categories, fill_value=0.0)
    return ref_p.to_numpy(), cur_p.to_numpy()


def psi_column(reference, current, numeric):
    """Population Stability Index: <0.1 stable, 0.1-0.25 moderate, >0.25 major shift."""
    if reference.dropna().empty or current.dropna().empty:
        return 0.0
    if numeric:
        ref_p, cur_p = _numeric_proportions(reference, current)
    else:
        ref_p, cur_p = _category_proportions(reference, current)
    ref_p = np.clip(ref_p, EPS, None)
    cur_p = np.clip(cur_p, EPS, None)
    return float(np.sum((cur_p - ref_p) * np.log(cur_p / ref_p)))


def detect_drift(reference, current, psi_threshold=0.2, share_threshold=0.3):
    columns = [c for c in reference.columns if c in current.columns]
    scores = {
        c: round(psi_column(reference[c], current[c], c in NUMERIC), 4) for c in columns
    }
    drifted = sorted(
        [c for c, s in scores.items() if s > psi_threshold], key=lambda c: -scores[c]
    )
    share = len(drifted) / len(columns) if columns else 0.0
    return {
        "psi": scores,
        "drifted_features": drifted,
        "drift_share": round(share, 3),
        "dataset_drift": share >= share_threshold,
    }


def prediction_drift(reference, current_probs, model_path):
    """Compare predicted churn probabilities now vs. on the training data."""
    if not Path(model_path).exists():
        return None
    model = joblib.load(model_path)
    ref_probs = pd.Series(model.predict_proba(reference)[:, 1])
    return {
        "psi": round(psi_column(ref_probs, current_probs, True), 4),
        "reference_mean": round(float(ref_probs.mean()), 3),
        "current_mean": round(float(current_probs.mean()), 3),
    }


def format_alert(result, prediction, rows):
    lines = [
        "DRIFT ALERT: churn model input data has shifted",
        f"Rows analysed: {rows}",
        f"Drifted features: {len(result['drifted_features'])} of {len(result['psi'])} "
        f"({result['drift_share']:.0%})",
    ]
    for name in result["drifted_features"][:5]:
        lines.append(f"  - {name}: PSI {result['psi'][name]:.2f}")
    if prediction:
        lines.append(
            f"Prediction drift: PSI {prediction['psi']:.2f} (mean churn probability "
            f"{prediction['reference_mean']:.2f} -> {prediction['current_mean']:.2f})"
        )
    lines.append("Suggested action: retrain with python -m src.monitor --retrain")
    return "\n".join(lines)


def _drift_preset(preset_class, drift_share):
    """Use our drift-share threshold in Evidently's report if this version supports it."""
    try:
        return preset_class(drift_share=drift_share)
    except TypeError:
        return preset_class()


def write_evidently_report(reference, current, path, drift_share=0.5):
    """Save an Evidently HTML drift report. Works with old and new Evidently versions."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    columns = [c for c in reference.columns if c in current.columns]
    ref, cur = reference[columns], current[columns]
    numeric = [c for c in columns if c in NUMERIC]
    categorical = [c for c in columns if c not in NUMERIC]
    errors = []

    try:  # Evidently 0.7 and newer
        from evidently import DataDefinition, Dataset, Report
        from evidently.presets import DataDriftPreset

        definition = DataDefinition(
            numerical_columns=numeric, categorical_columns=categorical
        )
        ref_ds = Dataset.from_pandas(ref, data_definition=definition)
        cur_ds = Dataset.from_pandas(cur, data_definition=definition)
        report = Report([_drift_preset(DataDriftPreset, drift_share)])
        report.run(cur_ds, ref_ds).save_html(str(path))
        return True
    except Exception as exc:
        errors.append(f"new API: {exc}")

    try:  # Evidently 0.4 to 0.6
        from evidently.metric_preset import DataDriftPreset
        from evidently.report import Report

        report = Report(metrics=[_drift_preset(DataDriftPreset, drift_share)])
        report.run(reference_data=ref, current_data=cur)
        report.save_html(str(path))
        return True
    except Exception as exc:
        errors.append(f"legacy API: {exc}")

    print("Evidently report skipped (" + "; ".join(errors) + ")")
    return False


def trigger_retraining():
    print("Triggering the retraining pipeline...")
    for cmd in ([sys.executable, "src/train.py"], [sys.executable, "-m", "src.register"]):
        subprocess.run(cmd, check=False)


def main(argv=None):
    parser = argparse.ArgumentParser(description="Check logged predictions for drift")
    parser.add_argument("--retrain", action="store_true", help="retrain if drift is found")
    parser.add_argument("--no-report", action="store_true", help="skip the Evidently report")
    args = parser.parse_args(argv)

    params = load_params()
    cfg = params["monitoring"]
    log_path = Path(cfg["prediction_log"])
    if not log_path.exists():
        print(f"No prediction log at {log_path}. Send predictions to the API "
              "or run: python -m src.simulate_traffic")
        return 0

    log = pd.read_csv(log_path).tail(cfg["window"])
    if len(log) < cfg["min_rows"]:
        print(f"Only {len(log)} predictions logged, need at least {cfg['min_rows']}. Skipping.")
        return 0

    reference = load_data(params["data"]["path"]).drop(columns=["Churn"])
    current = log[[c for c in reference.columns if c in log.columns]]

    result = detect_drift(
        reference, current, cfg["psi_threshold"], cfg["drift_share_threshold"]
    )
    prediction = None
    if "probability" in log.columns:
        prediction = prediction_drift(reference, log["probability"], "model/model.joblib")

    drift = result["dataset_drift"] or bool(
        prediction and prediction["psi"] > cfg["psi_threshold"]
    )

    print(f"Rows analysed: {len(log)}")
    print(f"Drifted features: {len(result['drifted_features'])} of {len(result['psi'])}")
    for name in result["drifted_features"]:
        print(f"  {name}: PSI {result['psi'][name]:.2f}")
    if prediction:
        print(f"Prediction drift: PSI {prediction['psi']:.2f} (mean churn probability "
              f"{prediction['reference_mean']:.2f} -> {prediction['current_mean']:.2f})")

    out_dir = Path(cfg["report_path"]).parent
    out_dir.mkdir(parents=True, exist_ok=True)
    status = {
        "checked_at": datetime.now(timezone.utc).isoformat(),
        "rows": int(len(log)),
        "drift_detected": drift,
        **result,
        "prediction_drift": prediction,
    }
    (out_dir / "drift_status.json").write_text(json.dumps(status, indent=2), encoding="utf-8")

    if not args.no_report and write_evidently_report(
        reference, current, cfg["report_path"], cfg["drift_share_threshold"]
    ):
        print(f"Evidently report saved to {cfg['report_path']}")

    if not drift:
        print("No significant drift detected.")
        return 0

    print("DRIFT DETECTED")
    delivered = send_alert(format_alert(result, prediction, len(log)))
    if delivered:
        print("Alert sent to Telegram and saved to logs/alerts.log")
    else:
        print("Alert saved to logs/alerts.log (Telegram not configured or unreachable)")
    if args.retrain:
        trigger_retraining()
    return 0


if __name__ == "__main__":
    sys.exit(main())