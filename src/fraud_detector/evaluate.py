"""Métricas de avaliação com foco em fraude: AUC-ROC, F1, threshold ótimo por custo real."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    roc_auc_score,
)

# Custo fixo estimado de investigar/bloquear uma transação legítima por engano.
# Não vem do dataset — é um parâmetro de negócio documentado explicitamente aqui.
CUSTO_OPERACIONAL_FP = 5.0


def optimal_threshold(y_train: list[int], proba_train: list[float]) -> float:
    """
    Encontra o threshold que minimiza o custo esperado usando SOMENTE dados de treino.
    Nunca deve receber y_test ou proba_test — chamá-la com dados de teste é data leakage.

    Custo por threshold t:
      custo_FN(t) = número de fraudes classificadas como legítimas × CUSTO_OPERACIONAL_FP
                    (proxy no treino — no teste usamos Amount real)
      custo_FP(t) = número de legítimas bloqueadas × CUSTO_OPERACIONAL_FP
    """
    y_arr = np.array(y_train)
    p_arr = np.array(proba_train)

    thresholds = np.linspace(0.01, 0.99, 200)
    best_cost = float("inf")
    best_t = 0.5

    for t in thresholds:
        preds = (p_arr >= t).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_arr, preds, labels=[0, 1]).ravel()
        # No treino não temos Amount por fraude, então usamos contagens ponderadas.
        # CUSTO_OPERACIONAL_FP como proxy de custo unitário em ambos os lados
        # mantém a escala consistente com o custo_fp do teste.
        cost = fn * CUSTO_OPERACIONAL_FP * 20 + fp * CUSTO_OPERACIONAL_FP
        if cost < best_cost:
            best_cost = cost
            best_t = float(t)

    return best_t


def compute(
    y_train: list[int],
    proba_train: list[float],
    y_test: list[int],
    proba_test: list[float],
    amounts_test: pd.Series,
    threshold: float | None = None,
) -> dict:
    """
    Calcula métricas no conjunto de TESTE usando threshold decidido no TREINO.

    Fluxo sem leakage:
      1. threshold = optimal_threshold(y_train, proba_train)   ← só treino
      2. métricas   = compute(..., y_test, proba_test, amounts_test, threshold)

    custo_fn: soma do Amount das fraudes não detectadas (dinheiro que escapou).
    custo_fp: FP × CUSTO_OPERACIONAL_FP (custo de revisar bloqueio indevido).
    """
    if threshold is None:
        threshold = optimal_threshold(y_train, proba_train)

    y_arr = np.array(y_test)
    p_arr = np.array(proba_test)
    amt = np.array(amounts_test)

    preds = (p_arr >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_arr, preds, labels=[0, 1]).ravel()

    # Índices dos falsos negativos (fraudes reais classificadas como legítimas)
    fn_mask = (y_arr == 1) & (preds == 0)
    custo_fn = float(amt[fn_mask].sum())
    custo_fp = float(fp * CUSTO_OPERACIONAL_FP)

    return {
        "threshold_usado": round(threshold, 4),
        "auc_roc": round(float(roc_auc_score(y_arr, p_arr)), 4),
        "auc_pr": round(float(average_precision_score(y_arr, p_arr)), 4),
        "f1": round(float(f1_score(y_arr, preds)), 4),
        "verdadeiros_positivos": int(tp),
        "falsos_positivos": int(fp),
        "falsos_negativos": int(fn),
        "verdadeiros_negativos": int(tn),
        "precisao": round(float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0, 4),
        "recall": round(float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0, 4),
        "custo_fn_euros": round(custo_fn, 2),
        "custo_fp_euros": round(custo_fp, 2),
        "custo_total_euros": round(custo_fn + custo_fp, 2),
        "custo_operacional_fp": CUSTO_OPERACIONAL_FP,
    }
