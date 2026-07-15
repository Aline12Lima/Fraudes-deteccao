"""Treina e carrega o RandomForestClassifier de detecção de fraude."""

from __future__ import annotations

import time
from pathlib import Path

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

MODEL_PATH = Path("models") / "rf_fraud.pkl"


def train(X_train: pd.DataFrame, y_train: pd.Series, path: Path = MODEL_PATH) -> tuple:
    """
    Treina RandomForestClassifier SOMENTE no conjunto de treino e serializa em models/.
    class_weight='balanced' compensa o desbalanceamento (492 fraudes em 284k linhas)
    sem precisar reamostrar.
    Retorna (modelo, tempo_em_segundos).
    """
    path.parent.mkdir(parents=True, exist_ok=True)

    clf = RandomForestClassifier(
        n_estimators=200,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1,
    )

    t0 = time.time()
    clf.fit(X_train, y_train)
    elapsed = time.time() - t0

    joblib.dump(clf, path)
    return clf, elapsed


def load_model(path: Path = MODEL_PATH):
    """Carrega o modelo treinado localmente. Levanta FileNotFoundError se não existir."""
    if not path.exists():
        raise FileNotFoundError(
            f"Modelo não encontrado em {path}. Execute 'detect score <csv>' primeiro."
        )
    return joblib.load(path)


def predict(model, X: pd.DataFrame) -> tuple[list[int], list[float]]:
    """
    Retorna (classes previstas com threshold=0.5, probabilidades de fraude).
    O threshold definitivo é calculado pelo evaluate.py sobre o treino.
    """
    proba = model.predict_proba(X)[:, 1]
    classes = (proba >= 0.5).astype(int).tolist()
    return classes, proba.tolist()
