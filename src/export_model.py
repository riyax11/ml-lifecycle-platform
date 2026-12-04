import json
from pathlib import Path

import joblib
import mlflow
import mlflow.sklearn
from mlflow import MlflowClient

from src.train import load_params


def load_champion_pipeline(client, name, version):
    """Try the most reliable locations of the champion model, in order."""
    run_id = version.tags.get("run_id")
    candidates = []

    if run_id:
        run = client.get_run(run_id)
        saved_uri = run.data.tags.get("model_uri")
        if saved_uri:
            candidates.append(saved_uri)
        candidates.append(f"runs:/{run_id}/model")

    candidates.append(f"models:/{name}@champion")
    candidates.append(f"models:/{name}/{version.version}")

    errors = []
    for uri in candidates:
        try:
            pipeline = mlflow.sklearn.load_model(uri)
            print(f"Loaded model from {uri}")
            return pipeline
        except Exception as exc:
            errors.append(f"{uri}: {exc}")

    raise RuntimeError("Could not load the champion model:\n" + "\n".join(errors))


def main():
    params = load_params()
    name = params["promotion"]["model_name"]

    mlflow.set_tracking_uri(params["mlflow"]["tracking_uri"])
    client = MlflowClient()

    version = client.get_model_version_by_alias(name, "champion")
    pipeline = load_champion_pipeline(client, name, version)

    out = Path("model")
    out.mkdir(exist_ok=True)
    joblib.dump(pipeline, out / "model.joblib")

    metadata = {
        "model_name": name,
        "version": str(version.version),
        "f1": version.tags.get("score"),
        "roc_auc": version.tags.get("roc_auc"),
        "run_id": version.tags.get("run_id"),
    }
    (out / "metadata.json").write_text(json.dumps(metadata, indent=2))
    print(f"Exported {name} version {version.version} to {out}/")


if __name__ == "__main__":
    main()