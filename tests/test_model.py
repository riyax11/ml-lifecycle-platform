from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from src.train import build_preprocessor, load_data, load_params


def test_model_meets_minimum_quality():
    params = load_params()
    d = params["data"]
    gate = params["thresholds"]

    df = load_data(d["path"])
    X, y = df.drop(columns=["Churn"]), df["Churn"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=d["test_size"], random_state=d["random_state"], stratify=y
    )

    pipeline = Pipeline([
        ("preprocess", build_preprocessor(X_train)),
        ("model", LogisticRegression(class_weight="balanced", max_iter=1000)),
    ])
    pipeline.fit(X_train, y_train)

    f1 = f1_score(y_test, pipeline.predict(X_test))
    auc = roc_auc_score(y_test, pipeline.predict_proba(X_test)[:, 1])

    assert f1 >= gate["min_f1"], f"F1 {f1:.3f} is below {gate['min_f1']}"
    assert auc >= gate["min_roc_auc"], f"ROC-AUC {auc:.3f} is below {gate['min_roc_auc']}"