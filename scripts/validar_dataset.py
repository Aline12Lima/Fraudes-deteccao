"""Verifica se o creditcard.csv é o ULB original, não uma versão modificada."""

import pandas as pd

CAMINHO = "data/raw/creditcard.csv"

LINHAS_ESPERADAS = 284_807
FRAUDES_ESPERADAS = 492

df = pd.read_csv(CAMINHO)

linhas = len(df)
fraudes = int(df["Class"].sum())
taxa = df["Class"].mean() * 100

print(f"Linhas   : {linhas:,}  (esperado {LINHAS_ESPERADAS:,})")
print(f"Fraudes  : {fraudes}      (esperado {FRAUDES_ESPERADAS})")
print(f"Taxa     : {taxa:.4f}%   (esperado 0.1727%)")
print(f"Colunas  : {list(df.columns)}")
print(f"Amount   : min={df.Amount.min()} max={df.Amount.max()} media={df.Amount.mean():.2f}")
print()

ok = True
if linhas != LINHAS_ESPERADAS:
    print("❌ Número de linhas não bate — dataset foi modificado.")
    ok = False
if fraudes != FRAUDES_ESPERADAS:
    print("❌ Número de fraudes não bate — provável SMOTE ou undersampling.")
    ok = False
if abs(df.Amount.mean()) < 1:
    print("❌ Amount parece normalizado — precisamos dos valores em euros.")
    ok = False
if list(df.columns)[0] != "Time" or list(df.columns)[-1] != "Class":
    print("❌ Ordem das colunas diferente do original.")
    ok = False

print("✅ Dataset íntegro. Pode seguir." if ok else "\n⚠️  NÃO use este arquivo.")
