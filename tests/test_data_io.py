"""Testes para data_io.py."""

import pytest
import pandas as pd

from fraud_detector.data_io import load, split_features_label, split_train_test, summary, DataValidationError, FEATURE_COLS, LABEL_COL


def _make_csv(n_rows: int = 100, n_fraud: int = 10) -> str:
    """Gera um CSV mínimo compatível com o schema ULB."""
    data = {col: [0.0] * n_rows for col in FEATURE_COLS}
    data[LABEL_COL] = [1] * n_fraud + [0] * (n_rows - n_fraud)
    return pd.DataFrame(data).to_csv(index=False)


def test_load_valid(tmp_path):
    csv_path = tmp_path / "test.csv"
    csv_path.write_text(_make_csv())
    df = load(csv_path)
    assert len(df) == 100
    assert LABEL_COL in df.columns


def test_load_missing_columns(tmp_path):
    csv_path = tmp_path / "bad.csv"
    csv_path.write_text("col_errada,outra\n1,2\n")
    with pytest.raises(DataValidationError, match="Colunas ausentes"):
        load(csv_path)


def test_load_file_not_found():
    with pytest.raises(FileNotFoundError):
        load("/nao/existe.csv")


def test_split_features_label(tmp_path):
    csv_path = tmp_path / "test.csv"
    csv_path.write_text(_make_csv())
    df = load(csv_path)
    X, y = split_features_label(df)
    assert list(X.columns) == FEATURE_COLS
    assert y.name == LABEL_COL
    assert len(X) == len(y) == 100


def test_summary(tmp_path):
    csv_path = tmp_path / "test.csv"
    csv_path.write_text(_make_csv(n_rows=100, n_fraud=1))
    df = load(csv_path)
    s = summary(df)
    assert s["total_transacoes"] == 100
    assert s["fraudes"] == 1
    assert s["legitimas"] == 99
    assert s["taxa_fraude_pct"] == 1.0


def test_split_train_test_proporcao(tmp_path):
    csv_path = tmp_path / "test.csv"
    csv_path.write_text(_make_csv(n_rows=1000, n_fraud=10))
    df = load(csv_path)
    X_train, X_test, y_train, y_test = split_train_test(df)

    taxa_total  = df[LABEL_COL].mean() * 100
    taxa_treino = y_train.mean() * 100
    taxa_teste  = y_test.mean() * 100

    assert abs(taxa_treino - taxa_total) < 0.5, f"Treino desviou: {taxa_treino:.3f}% vs {taxa_total:.3f}%"
    assert abs(taxa_teste  - taxa_total) < 0.5, f"Teste desviou:  {taxa_teste:.3f}% vs {taxa_total:.3f}%"


def test_split_train_test_alinhamento(tmp_path):
    csv_path = tmp_path / "test.csv"
    csv_path.write_text(_make_csv())
    df = load(csv_path)
    X_train, X_test, y_train, y_test = split_train_test(df)

    assert (X_test["Amount"].index == y_test.index).all()
    assert (X_train["Amount"].index == y_train.index).all()
