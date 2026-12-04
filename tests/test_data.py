import pandas as pd
import pytest

from src.train import load_params
from src.validate import DataValidationError, check_data, validate_data


@pytest.fixture
def raw_df():
    return pd.read_csv(load_params()["data"]["path"])


def test_raw_data_is_valid(raw_df):
    assert validate_data(raw_df) == []


def test_negative_tenure_is_caught(raw_df):
    raw_df.loc[0, "tenure"] = -5
    assert any("tenure" in e for e in validate_data(raw_df))


def test_missing_column_is_caught(raw_df):
    assert validate_data(raw_df.drop(columns=["Contract"]))


def test_bad_churn_labels_are_caught(raw_df):
    raw_df.loc[0, "Churn"] = "Maybe"
    with pytest.raises(DataValidationError):
        check_data(raw_df)