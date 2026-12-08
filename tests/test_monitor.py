import numpy as np
import pandas as pd
import pytest

from src.alerts import send_alert
from src.monitor import detect_drift, psi_column
from src.simulate_traffic import apply_drift, sample_customers
from src.train import load_data, load_params


@pytest.fixture(scope="module")
def reference():
    params = load_params()
    return load_data(params["data"]["path"]).drop(columns=["Churn"])


def test_psi_is_zero_for_identical_numeric_data():
    values = pd.Series(np.random.default_rng(0).normal(50, 10, 2000))
    assert psi_column(values, values, numeric=True) < 0.001


def test_psi_detects_numeric_shift():
    rng = np.random.default_rng(0)
    ref = pd.Series(rng.normal(50, 10, 2000))
    cur = pd.Series(rng.normal(70, 10, 500))
    assert psi_column(ref, cur, numeric=True) > 0.25


def test_psi_detects_category_shift():
    ref = pd.Series(["a"] * 500 + ["b"] * 500)
    cur = pd.Series(["a"] * 95 + ["b"] * 5)
    assert psi_column(ref, cur, numeric=False) > 0.25


def test_no_drift_on_normal_traffic(reference):
    current = sample_customers(reference, 300, seed=1)
    assert detect_drift(reference, current)["dataset_drift"] is False


def test_drift_is_detected_after_shift(reference):
    current = apply_drift(sample_customers(reference, 300, seed=1), seed=1)
    result = detect_drift(reference, current)
    assert result["dataset_drift"] is True
    assert "tenure" in result["drifted_features"]


def test_alert_is_saved_even_without_telegram(tmp_path, monkeypatch):
    monkeypatch.delenv("TELEGRAM_BOT_TOKEN", raising=False)
    monkeypatch.delenv("TELEGRAM_CHAT_ID", raising=False)
    log = tmp_path / "alerts.log"
    assert send_alert("test alert", log_path=log) is False
    assert "test alert" in log.read_text(encoding="utf-8")