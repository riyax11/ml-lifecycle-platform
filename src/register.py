import sys

import mlflow
from mlflow import MlflowClient
from mlflow.exceptions import MlflowException

from src.train import load_params


def should_promote(new_score, current_score, min_improvement=0.0):
    """A model is promoted if there is no champion yet, or it beats the champion."""
    if current_score is None:
        return True
    return new_score > current_score + min_improvement


def get_champion(client, name):
    try:
        return client.get_model_version_by_alias(name, "champion")
    except MlflowException:
        return None


def main():
    params = load_params()
    cfg = params["promotion"]
    gate = params["thresholds"]
    name, metric = cfg["model_name"], cfg["metric"]

    mlflow.set_tracking_uri(params["mlflow"]["tracking_uri"])
    client = MlflowClient()

    # Look only at the latest training session (one run per model type)
    runs = mlflow.search_runs(
        experiment_names=[params["mlflow"]["experiment"]],
        order_by=["attributes.start_time DESC"],
        max_results=len(params["models"]),
    )
    if runs.empty:
        print("No training runs found. Run: python src/train.py")
        sys.exit(1)

    best = runs.sort_values(f"metrics.{metric}", ascending=False).iloc[0]
    run_id = best["run_id"]
    new_score = float(best[f"metrics.{metric}"])
    new_auc = float(best["metrics.roc_auc"])
    model_type = best.get("params.model_type", "unknown")
    print(f"Candidate: {model_type} (run {run_id[:8]}) {metric}={new_score:.3f} roc_auc={new_auc:.3f}")

    # Gate 1: minimum quality bar
    if new_score < gate["min_f1"] or new_auc < gate["min_roc_auc"]:
        print(f"REJECTED: below minimum quality (min_f1={gate['min_f1']}, "
              f"min_roc_auc={gate['min_roc_auc']})")
        sys.exit(1)

    # Gate 2: must beat the current champion
    champion = get_champion(client, name)
    current_score = float(champion.tags["score"]) if champion else None
    if champion and champion.tags.get("run_id") == run_id:
        print(f"Already the champion (version {champion.version}). Nothing to do.")
        return
    if current_score is not None:
        print(f"Current champion: version {champion.version} {metric}={current_score:.3f}")

    if not should_promote(new_score, current_score, cfg["min_improvement"]):
        print("REJECTED: candidate does not beat the current champion.")
        return

    uri = best.get("tags.model_uri")
    if not isinstance(uri, str):
        uri = f"runs:/{run_id}/model"
    mv = mlflow.register_model(
        uri, name,
        tags={"run_id": run_id, "score": str(new_score), "roc_auc": str(new_auc)},
    )
    client.set_registered_model_alias(name, "champion", mv.version)
    print(f"PROMOTED: {name} version {mv.version} is now the champion.")


if __name__ == "__main__":
    main()