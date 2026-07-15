# Fraud Detector

Detecção de fraude em transações de cartão de crédito com Random Forest, threshold otimizado por custo de negócio e explicabilidade via SHAP.

## O problema

Fraude em cartão de crédito é um problema de classificação extremamente desbalanceado: neste dataset, apenas **0,17%** das transações são fraudulentas. Um classificador que sempre prevê "legítima" acerta 99,83% das vezes — e é completamente inútil.

O objetivo aqui não foi só treinar um modelo, mas construir um pipeline que:

1. Não vaza informação do futuro para o treino
2. Otimiza a decisão pelo **custo real do erro**, não por acurácia
3. Explica *por que* cada transação foi sinalizada

## Resultado

Avaliado em um conjunto de teste (20% dos dados, nunca visto pelo modelo durante o treino ou a escolha do threshold):

| Métrica | Valor |
|---|---|
| AUC-ROC | 0.9613 |
| AUC-PR | 0.8669 |
| F1-Score | 0.8475 |
| Precisão | 0.9494 |
| Recall | 0.7653 |
| Threshold otimizado | 0.5813 |

Das 98 fraudes reais no teste, o modelo detectou 75 e perdeu 23 — um custo de **€4.481** em fraude não detectada, contra apenas **€20** em bloqueios indevidos (4 falsos positivos).

## Decisões de projeto (e os erros que evitei)

Esta seção existe porque a parte mais valiosa do projeto não foi o código que funcionou de primeira — foi identificar e corrigir três erros que, se não pegos, teriam produzido métricas bonitas e completamente falsas.

### 1. Treinar o modelo, não baixar um pronto

A primeira versão deste projeto usava um Random Forest pré-treinado publicado no Hugging Face. Duas descobertas mudaram essa decisão:

- **Vazamento de dados**: o modelo público foi treinado no dataset ULB *inteiro*. Avaliá-lo no mesmo CSV usado no treino dava AUC ~0.99 — número sem nenhum significado, porque o modelo já tinha "visto a resposta".
- **Risco de segurança**: carregar um `.pkl` de uma conta anônima via `pickle`/`joblib` executa código arbitrário no ato de desserializar. Não é hipotético — é o mecanismo do formato.

Solução: treinar um `RandomForestClassifier` localmente, apenas no split de treino (80%), com `class_weight='balanced'` para compensar o desbalanceamento sem precisar reamostrar.

### 2. Threshold decidido sem olhar o teste

O threshold de classificação (0.5813) é escolhido varrendo o espaço de decisão **usando somente o conjunto de treino**, minimizando o custo total. Só depois de fixado ele é aplicado ao teste. Isso evita a segunda forma mais comum de vazamento em detecção de fraude: otimizar a régua de decisão olhando para os dados que deveriam simular produção.

### 3. Custo real em vez de peso arbitrário

Modelos de fraude costumam usar uma constante arbitrária tipo "falso negativo custa 10× mais que falso positivo". Aqui, o dataset já contém o dado que importa: `Amount`.

```
custo_fn = soma do Amount das fraudes não detectadas   (dinheiro que realmente escapou)
custo_fp = nº de falsos positivos × custo operacional fixo de revisão (€5)
```

O resultado é uma métrica auditável — qualquer pessoa pode abrir o CSV, filtrar as transações classificadas como falso negativo e conferir a soma manualmente.

## Arquitetura

Pipeline de sentido único, com o núcleo de decisão isolado das bordas de I/O:

```
data_io    → carrega o CSV, valida schema, faz split treino/teste estratificado
model      → treina (ou carrega) o RandomForestClassifier
evaluate   → threshold ótimo (só no treino) + métricas de negócio (no teste)
explain    → SHAP — importância global e por transação
report     → relatório Markdown + HTML
cli        → orquestra tudo via Typer
```

## Como rodar

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e .
```

O dataset (Kaggle — [`mlg-ulb/creditcardfraud`](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud), 284.807 transações de cartão europeu, setembro de 2013) deve estar em `data/raw/creditcard.csv`. Não está incluído no repositório por tamanho (~144 MB) — ver `.gitignore`.

```bash
detect score data/raw/creditcard.csv
```

Na primeira execução o modelo é treinado (~20s) e salvo em `models/`. Nas seguintes, é carregado direto do disco. O comando gera `reports/creditcard.md` e `reports/creditcard.html` com métricas, matriz de confusão, custo do negócio e explicabilidade SHAP por transação.

Opções:

```
--threshold 0.3       usa um threshold fixo em vez do otimizado por custo
--reports-dir <pasta>  pasta de saída dos relatórios
--exemplos 5           quantas transações fraudulentas detalhar com SHAP
--sem-shap             pula SHAP (mais rápido, sem explicabilidade)
```

## Stack

Python · scikit-learn · SHAP · pandas · Typer · Jinja2 · pytest

## Testes

```bash
python -m pytest tests/ -v
```

13 testes cobrindo validação de schema, alinhamento do split treino/teste, e a lógica de custo (garantindo que `custo_fn` é de fato a soma de `Amount` das fraudes perdidas, não um número arbitrário).

## Limitações conhecidas

- O modelo foi avaliado em um único split treino/teste (holdout simples), não em validação cruzada — suficiente para portfólio, mas não para produção.
- `Amount` e `Time` não são normalizados antes do treino; o Random Forest não é sensível a escala, mas outros modelos (regressão logística, redes neurais) exigiriam esse passo.
- O custo operacional de falso positivo (€5) é uma estimativa simplificada, não um valor levantado de um caso real de negócio.

## Próximos passos possíveis

- Comparar contra um baseline de regressão logística com custo assimétrico
- Validação cruzada estratificada em vez de holdout único
- API simples (FastAPI) para servir predições em tempo real