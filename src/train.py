import mlflow
import mlflow.sklearn
import pandas as pd
import yaml
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, f1_score, precision_score,
                             recall_score, roc_auc_score)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier


def load_params(path="params.yaml"):
    with open(path) as f:
        return yaml.safe_load(f)


def load_data(path):
    df = pd.read_csv(path)
    df = df.drop(columns=["customerID"])
    # TotalCharges has a few blank strings, so convert to numbers (blanks become NaN)
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    df["Churn"] = df["Churn"].map({"Yes": 1, "No": 0})
    return df


def build_preprocessor(X):
    num_cols = X.select_dtypes(include="number").columns.tolist()
    cat_cols = [c for c in X.columns if c not in num_cols]
    numeric = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
    ])
    categorical = OneHotEncoder(handle_unknown="ignore")
    return ColumnTransformer([
        ("num", numeric, num_cols),
        ("cat", categorical, cat_cols),
    ])


def main():
    params = load_params()
    d = params["data"]

    df = load_data(d["path"])
    X = df.drop(columns=["Churn"])
    y = df["Churn"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=d["test_size"], random_state=d["random_state"], stratify=y
    )

    # Churners are the minority, so tell the models to pay more attention to them
    pos_weight = (y_train == 0).sum() / (y_train == 1).sum()

    m = params["models"]
    models = {
        "logistic_regression": LogisticRegression(
            class_weight="balanced", **m["logistic_regression"]),
        "random_forest": RandomForestClassifier(
            class_weight="balanced", random_state=d["random_state"],
            **m["random_forest"]),
        "xgboost": XGBClassifier(
            scale_pos_weight=pos_weight, eval_metric="logloss",
            random_state=d["random_state"], **m["xgboost"]),
    }

    mlflow.set_tracking_uri(params["mlflow"]["tracking_uri"])
    mlflow.set_experiment(params["mlflow"]["experiment"])

    results = []
    for name, model in models.items():
        pipeline = Pipeline([
            ("preprocess", build_preprocessor(X_train)),
            ("model", model),
        ])
        with mlflow.start_run(run_name=name):
            pipeline.fit(X_train, y_train)
            preds = pipeline.predict(X_test)
            proba = pipeline.predict_proba(X_test)[:, 1]

            metrics = {
                "accuracy": accuracy_score(y_test, preds),
                "precision": precision_score(y_test, preds),
                "recall": recall_score(y_test, preds),
                "f1": f1_score(y_test, preds),
                "roc_auc": roc_auc_score(y_test, proba),
            }

            mlflow.log_param("model_type", name)
            mlflow.log_params(m[name])
            mlflow.log_param("test_size", d["test_size"])
            mlflow.log_metrics(metrics)
            # Links this run to the exact data version used (DVC pointer file)
            mlflow.log_artifact(d["path"] + ".dvc")
            info = mlflow.sklearn.log_model(
                pipeline, name="model", serialization_format="cloudpickle"
            )
            mlflow.set_tag("model_uri", info.model_uri)

            results.append({"model": name, **metrics})

    print(pd.DataFrame(results).round(3).to_string(index=False))


if __name__ == "__main__":
    main()