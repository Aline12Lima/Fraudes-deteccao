"""Explicabilidade via SHAP — top features por transação e importância global."""

from __future__ import annotations

import pandas as pd
import shap


def global_importance(model, X: pd.DataFrame, max_samples: int = 2000) -> list[dict]:
    """
    Retorna importância global das features via SHAP (média |SHAP value|).
    Limita a max_samples para performance com datasets grandes.
    """
    sample = X.sample(n=min(max_samples, len(X)), random_state=42)
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(sample)

    # SHAP >= 0.46 retorna array 3D (n_samples, n_features, n_classes);
    # versões anteriores retornam lista [classe_0, classe_1].
    # Em ambos os casos pegamos os valores da classe 1 (fraude).
    import numpy as np
    sv = np.array(shap_values)
    if sv.ndim == 3:
        values = sv[:, :, 1]
    elif sv.ndim == 2 and isinstance(shap_values, list):
        values = sv  # já é a classe 1 extraída
    else:
        values = shap_values[1] if isinstance(shap_values, list) else sv

    importance = pd.Series(
        abs(values).mean(axis=0),
        index=X.columns,
    ).sort_values(ascending=False)

    return [
        {"feature": feat, "importancia_media": round(float(val), 6)}
        for feat, val in importance.items()
    ]


def explain_transactions(
    model, X: pd.DataFrame, indices: list[int]
) -> list[dict]:
    """
    Retorna top-5 features que mais contribuíram para cada transação indicada.
    indices: posições (iloc) das transações no DataFrame.
    """
    explainer = shap.TreeExplainer(model)
    subset = X.iloc[indices]
    shap_values = explainer.shap_values(subset)

    import numpy as np
    sv = np.array(shap_values)
    if sv.ndim == 3:
        values = sv[:, :, 1]
    elif sv.ndim == 2 and isinstance(shap_values, list):
        values = sv
    else:
        values = shap_values[1] if isinstance(shap_values, list) else sv

    results = []
    for i, idx in enumerate(indices):
        row_shap = pd.Series(values[i], index=X.columns)
        top5 = row_shap.abs().nlargest(5)
        results.append({
            "indice": idx,
            "top_features": [
                {"feature": feat, "shap_value": round(float(row_shap[feat]), 6)}
                for feat in top5.index
            ],
        })
    return results
