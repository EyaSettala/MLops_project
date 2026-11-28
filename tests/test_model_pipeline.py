"""Tests unitaires de model_pipeline.py."""

import pandas as pd
import pytest

from model_pipeline import load_model, prepare_data, save_model, train_model


@pytest.fixture
def csv_path(tmp_path):
    """Petit CSV synthétique au même format que Churn_Modelling.csv."""
    n = 40
    df = pd.DataFrame(
        {
            "RowNumber": range(1, n + 1),
            "CustomerId": range(1000, 1000 + n),
            "Surname": ["Test"] * n,
            "CreditScore": [600 + i for i in range(n)],
            "Geography": ["France", "Spain"] * (n // 2),
            "Gender": ["Male", "Female"] * (n // 2),
            "Age": [20 + i for i in range(n)],
            "Tenure": [i % 10 for i in range(n)],
            "Balance": [float(i * 100) for i in range(n)],
            "NumOfProducts": [1 + i % 3 for i in range(n)],
            "HasCrCard": [i % 2 for i in range(n)],
            "IsActiveMember": [(i + 1) % 2 for i in range(n)],
            "EstimatedSalary": [50000.0 + i for i in range(n)],
            "Exited": [i % 2 for i in range(n)],
        }
    )
    path = tmp_path / "churn.csv"
    df.to_csv(path, index=False)
    return str(path)


def test_prepare_data_split_and_columns(csv_path):
    x_train, x_test, y_train, y_test = prepare_data(csv_path, test_size=0.25)
    assert len(x_train) == 30 and len(x_test) == 10
    assert len(y_train) == 30 and len(y_test) == 10
    for col in ("RowNumber", "CustomerId", "Surname", "Geography", "Exited"):
        assert col not in x_train.columns


def test_prepare_data_missing_target(tmp_path):
    path = tmp_path / "bad.csv"
    pd.DataFrame({"Gender": ["Male", "Female"]}).to_csv(path, index=False)
    with pytest.raises(ValueError):
        prepare_data(str(path))


def test_train_save_load_roundtrip(csv_path, tmp_path):
    x_train, x_test, y_train, _ = prepare_data(csv_path)
    model = train_model(x_train, y_train, n_estimators=5)
    model_file = str(tmp_path / "model.joblib")
    save_model(model, model_file)
    loaded = load_model(model_file)
    assert list(loaded.predict(x_test)) == list(model.predict(x_test))
