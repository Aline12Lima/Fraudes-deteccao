"""Carrega e valida o dataset de fraude (ULB Credit Card Fraud)."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

FEATURE_COLS = ["Time"] + [f"V{i}" for i in range(1, 29)] + ["Amount"]
LABEL_COL = "Class"
REQUIRED_COLS = set(FEATURE_COLS + [LABEL_COL])


class DataValidationError(ValueError):
    pass


def load(path: str | Path) -> pd.DataFrame:
    """Carrega o CSV e valida que tem as colunas esperadas do dataset ULB."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Arquivo não encontrado: {path}")

    df = pd.read_csv(path)

    missing = REQUIRED_COLS - set(df.columns)
    if missing:
        raise DataValidationError(
            f"Colunas ausentes no CSV: {sorted(missing)}\n"
            "Esperado: dataset ULB Credit Card Fraud (Kaggle)."
        )

    nulls = df[list(REQUIRED_COLS)].isnull().sum()
    cols_com_null = nulls[nulls > 0]
    if not cols_com_null.empty:
        raise DataValidationError(f"Valores nulos encontrados:\n{cols_com_null}")

    invalidos = df[LABEL_COL].isin([0, 1])
    if not invalidos.all():
        raise DataValidationError("Coluna 'Class' deve conter apenas 0 (legítima) ou 1 (fraude).")

    return df


def split_features_label(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Separa features (X) e label (y)."""
    return df[FEATURE_COLS], df[LABEL_COL]


def split_train_test(
    df: pd.DataFrame,
    test_size: float = 0.2,
    random_state: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """
    Divide em treino e teste preservando a proporção de fraude (stratify).
    Retorna (X_train, X_test, y_train, y_test) — sem reset de índice.
    amounts_test = X_test["Amount"] está alinhado com y_test por construção.
    """
    X, y = split_features_label(df)
    return train_test_split(X, y, test_size=test_size, random_state=random_state, stratify=y)


def summary(df: pd.DataFrame) -> dict:
    """Retorna estatísticas básicas do dataset para o relatório."""
    total = len(df)
    fraudes = int(df[LABEL_COL].sum())
    return {
        "total_transacoes": total,
        "fraudes": fraudes,
        "legitimas": total - fraudes,
        "taxa_fraude_pct": round(fraudes / total * 100, 4),
    }
