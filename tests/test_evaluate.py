"""Testes para evaluate.py."""

import pandas as pd
from fraud_detector.evaluate import compute, optimal_threshold, CUSTO_OPERACIONAL_FP


def _make_data(n_legit: int = 90, n_fraud: int = 10):
    """Dados sintéticos com separação perfeita entre classes."""
    y = [0] * n_legit + [1] * n_fraud
    proba = [0.05] * n_legit + [0.95] * n_fraud
    # Amount: legítimas com valor baixo, fraudes com valor alto para testar custo real
    amounts = pd.Series([10.0] * n_legit + [200.0] * n_fraud)
    return y, proba, amounts


def test_optimal_threshold_usa_so_treino():
    """optimal_threshold só recebe dados de treino — confirma que retorna float válido."""
    y_train, proba_train, _ = _make_data()
    t = optimal_threshold(y_train, proba_train)
    assert 0.0 < t < 1.0


def test_compute_modelo_perfeito():
    """Com separação perfeita, AUC=1.0, F1=1.0 e custo_fn=0."""
    y_train, proba_train, amounts_train = _make_data()
    y_test, proba_test, amounts_test = _make_data(n_legit=45, n_fraud=5)

    m = compute(y_train, proba_train, y_test, proba_test, amounts_test)

    assert m["auc_roc"] == 1.0
    assert m["f1"] == 1.0
    assert m["verdadeiros_positivos"] == 5
    assert m["falsos_negativos"] == 0
    assert m["custo_fn_euros"] == 0.0


def test_compute_threshold_manual():
    """Threshold fixo deve ser respeitado."""
    y_train, proba_train, _ = _make_data()
    y_test, proba_test, amounts_test = _make_data()

    m = compute(y_train, proba_train, y_test, proba_test, amounts_test, threshold=0.5)
    assert m["threshold_usado"] == 0.5


def test_compute_custo_fn_soma_amount():
    """custo_fn deve ser a soma do Amount das fraudes não detectadas (FN)."""
    # Forçar um FN: fraude com proba abaixo do threshold
    y_train = [0] * 90 + [1] * 10
    proba_train = [0.05] * 90 + [0.95] * 10

    # No teste: duas fraudes, uma com proba alta (detectada) e uma com proba baixa (FN)
    y_test = [0, 0, 1, 1]
    proba_test = [0.1, 0.1, 0.9, 0.1]   # segunda fraude vai ser FN com threshold ~0.5
    amounts_test = pd.Series([50.0, 30.0, 100.0, 250.0])

    m = compute(y_train, proba_train, y_test, proba_test, amounts_test, threshold=0.5)

    # FN é o índice 3 (fraude com proba=0.1) → Amount = 250.0
    assert m["falsos_negativos"] == 1
    assert m["custo_fn_euros"] == 250.0


def test_compute_custo_fp_usa_constante():
    """custo_fp deve ser FP × CUSTO_OPERACIONAL_FP."""
    y_train = [0] * 90 + [1] * 10
    proba_train = [0.05] * 90 + [0.95] * 10

    # No teste: duas legítimas com proba alta (FP) e uma fraude detectada
    y_test = [0, 0, 1]
    proba_test = [0.9, 0.9, 0.9]
    amounts_test = pd.Series([10.0, 10.0, 100.0])

    m = compute(y_train, proba_train, y_test, proba_test, amounts_test, threshold=0.5)

    assert m["falsos_positivos"] == 2
    assert m["custo_fp_euros"] == round(2 * CUSTO_OPERACIONAL_FP, 2)


def test_compute_chaves_completas():
    """Todas as chaves esperadas devem estar presentes no resultado."""
    y_train, proba_train, _ = _make_data()
    y_test, proba_test, amounts_test = _make_data()

    m = compute(y_train, proba_train, y_test, proba_test, amounts_test)

    expected_keys = {
        "threshold_usado", "auc_roc", "auc_pr", "f1",
        "verdadeiros_positivos", "falsos_positivos",
        "falsos_negativos", "verdadeiros_negativos",
        "precisao", "recall",
        "custo_fn_euros", "custo_fp_euros", "custo_total_euros",
        "custo_operacional_fp",
    }
    assert expected_keys.issubset(m.keys())
