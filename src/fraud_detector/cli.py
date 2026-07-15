"""CLI do fraud-detector — comando `detect`."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import typer

app = typer.Typer(
    name="detect",
    help="Detecta fraudes em transações de cartão de crédito.",
    add_completion=False,
    no_args_is_help=True,
)


@app.callback()
def _root() -> None:
    """Fraud Detector — use 'detect score <csv>' para analisar."""


@app.command()
def score(
    csv: Path = typer.Argument(..., help="Caminho para o CSV do dataset ULB (Kaggle)."),
    threshold: Optional[float] = typer.Option(
        None, "--threshold", "-t",
        help="Threshold fixo (padrão: otimizado por custo no conjunto de treino).",
    ),
    reports_dir: Path = typer.Option(
        Path("reports"), "--reports-dir", "-r",
        help="Pasta de saída dos relatórios.",
    ),
    n_exemplos: int = typer.Option(
        5, "--exemplos", "-e",
        help="Número de transações fraudulentas para exemplificar no relatório.",
    ),
    sem_shap: bool = typer.Option(
        False, "--sem-shap",
        help="Pula SHAP (mais rápido, sem explicabilidade).",
    ),
    forcar_treino: bool = typer.Option(
        False, "--forcar-treino",
        help="Retreina o modelo mesmo que já exista um salvo em models/.",
    ),
) -> None:
    """
    Fluxo: load → split_train_test → train (ou load) → optimal_threshold(treino)
           → compute(teste) → SHAP → relatório.
    """
    import numpy as np
    import fraud_detector.data_io as data_io
    import fraud_detector.model as model_mod
    import fraud_detector.evaluate as evaluate
    import fraud_detector.explain as explain
    import fraud_detector.report as report

    # 1. Carregar e dividir
    typer.echo(f"[1/6] Carregando dataset: {csv}")
    df = data_io.load(csv)
    dados = data_io.summary(df)
    typer.echo(
        f"      {dados['total_transacoes']:,} transações | "
        f"{dados['fraudes']} fraudes ({dados['taxa_fraude_pct']}%)"
    )

    typer.echo("[2/6] Dividindo treino/teste (80/20, stratify)...")
    X_train, X_test, y_train, y_test = data_io.split_train_test(df)
    typer.echo(
        f"      Treino: {len(X_train):,} linhas, {int(y_train.sum())} fraudes | "
        f"Teste: {len(X_test):,} linhas, {int(y_test.sum())} fraudes"
    )

    # 2. Treinar ou carregar modelo
    modelo_existe = model_mod.MODEL_PATH.exists() and not forcar_treino
    if modelo_existe:
        typer.echo("[3/6] Carregando modelo já treinado em models/...")
        modelo = model_mod.load_model()
    else:
        typer.echo("[3/6] Treinando RandomForest (n_estimators=200, class_weight=balanced)...")
        modelo, tempo = model_mod.train(X_train, y_train)
        typer.echo(f"      Treino concluído em {tempo:.1f}s — salvo em {model_mod.MODEL_PATH}")

    # 3. Threshold decidido SOMENTE no treino — teste não é acessado aqui
    typer.echo("[4/6] Calculando threshold ótimo no conjunto de treino...")
    _, proba_train = model_mod.predict(modelo, X_train)
    if threshold is not None:
        t = threshold
        typer.echo(f"      Threshold fixado manualmente: {t}")
    else:
        t = evaluate.optimal_threshold(y_train.tolist(), proba_train)
        typer.echo(f"      Threshold ótimo encontrado: {t:.4f}")

    # 4. Métricas no teste
    typer.echo("[5/6] Avaliando no conjunto de teste...")
    _, proba_test = model_mod.predict(modelo, X_test)
    amounts_test = X_test["Amount"]
    metricas = evaluate.compute(
        y_train.tolist(), proba_train,
        y_test.tolist(), proba_test,
        amounts_test,
        threshold=t,
    )
    typer.echo(
        f"      AUC-ROC: {metricas['auc_roc']} | F1: {metricas['f1']} | "
        f"FN: {metricas['falsos_negativos']} | FP: {metricas['falsos_positivos']}"
    )
    typer.echo(
        f"      Custo FN: € {metricas['custo_fn_euros']:,.2f} | "
        f"Custo FP: € {metricas['custo_fp_euros']:,.2f}"
    )

    # 5. SHAP
    importancia: list[dict] = []
    exemplos_fraude: list[dict] = []

    if not sem_shap:
        typer.echo("[6/6] Calculando SHAP...")
        importancia = explain.global_importance(modelo, X_test)

        fn_indices = list(np.where(
            (np.array(proba_test) >= t) & (y_test.values == 1)
        )[0])
        sample_indices = fn_indices[:n_exemplos]
        if sample_indices:
            exemplos_fraude = explain.explain_transactions(modelo, X_test, sample_indices)
    else:
        typer.echo("[6/6] SHAP ignorado (--sem-shap).")

    # 6. Relatório
    stem = Path(csv).stem
    md_path, html_path = report.generate(
        dataset_path=str(csv),
        dados=dados,
        metricas=metricas,
        importancia=importancia,
        exemplos_fraude=exemplos_fraude,
        modelo="RandomForestClassifier(n_estimators=200, class_weight='balanced')",
        reports_dir=reports_dir,
        stem=stem,
    )

    typer.echo("")
    typer.echo("Relatório gerado:")
    typer.echo(f"  Markdown : {md_path}")
    typer.echo(f"  HTML     : {html_path}")


def main() -> None:
    app()
