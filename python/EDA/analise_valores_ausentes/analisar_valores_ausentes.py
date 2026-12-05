import os
from dotenv import load_dotenv
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.cluster import AgglomerativeClustering
from sklearn.preprocessing import StandardScaler

load_dotenv() 

caminho_csv = os.getenv("dataset_NaN")
caminho_csv_normalizado = os.path.normpath(caminho_csv)

df = pd.read_csv(caminho_csv_normalizado, sep=';')

print(f"Número de registros: {df.shape[0]:,}")
print(f"Número de variáveis: {df.shape[1]:,}")

# Quantidade absoluta de valores ausentes
missing_count = df.isna().sum()

# Percentual de valores ausentes
missing_percentage = df.isna().mean() * 100

missing_summary = pd.DataFrame({
    "variavel": df.columns,
    "ausentes": missing_count.values,
    "presentes": df.notna().sum().values,
    "total": len(df),
    "percentual_ausencia": missing_percentage.values
})

missing_summary = missing_summary.sort_values(
    by="percentual_ausencia",
    ascending=False
).reset_index(drop=True)


print("\n=== AUSÊNCIA POR VARIÁVEL ===")
print(missing_summary.to_string(index=False))

print("\n=== 10 VARIÁVEIS COM MAIOR AUSÊNCIA ===")

print(
    missing_summary[
        ["variavel", "ausentes", "percentual_ausencia"]
    ].head(10).to_string(index=False)
)

def classificar_ausencia(percentual):
    if percentual == 0:
        return "0% - nenhuma ausência"
    elif percentual < 10:
        return "0–10%"
    elif percentual < 20:
        return "10–20%"
    elif percentual < 30:
        return "20–30%"
    elif percentual < 40:
        return "30–40%"
    elif percentual < 50:
        return "40–50%"
    elif percentual < 75:
        return "50–75%"
    else:
        return "75–100%"


missing_summary["grupo_ausencia"] = (
    missing_summary["percentual_ausencia"]
    .apply(classificar_ausencia)
)

print("\n=== QUANTIDADE DE VARIÁVEIS POR FAIXA DE AUSÊNCIA ===")

print(
    missing_summary["grupo_ausencia"]
    .value_counts()
)


# ============================================================
# GRUPOS DE VARIÁVEIS COM AUSÊNCIA SEMELHANTE
# ============================================================

# Agrupamento de variáveis segundo o percentual de ausência.

# Definição das faixas
bins = [
    -0.01,
    1,
    5,
    10,
    20,
    30,
    40,
    50,
    60,
    70,
    80,
    90,
    100
]

labels = [
    "0–1%",
    "1–5%",
    "5–10%",
    "10–20%",
    "20–30%",
    "30–40%",
    "40–50%",
    "50–60%",
    "60–70%",
    "70–80%",
    "80–90%",
    "90–100%"
]

missing_summary["faixa_ausencia"] = pd.cut(
    missing_summary["percentual_ausencia"],
    bins=bins,
    labels=labels
)

print("\n=== GRUPOS DE VARIÁVEIS COM AUSÊNCIA SEMELHANTE ===")

grupos = (
    missing_summary
    .groupby("faixa_ausencia", observed=True)["variavel"]
    .apply(list)
)

for grupo, variaveis in grupos.items():
    print(f"\n{grupo} — {len(variaveis)} variáveis")

    for variavel in variaveis:
        percentual = missing_summary.loc[
            missing_summary["variavel"] == variavel,
            "percentual_ausencia"
        ].iloc[0]

        print(f"  {variavel}: {percentual:.2f}%")



# QUANTIDADE DE VARIÁVEIS AUSENTES POR REGISTRO

df["quantidade_ausentes"] = df.isna().sum(axis=1)

print("\n=== QUANTIDADE DE VARIÁVEIS AUSENTES POR REGISTRO ===")

registro_missing = (
    df["quantidade_ausentes"]
    .value_counts()
    .sort_index()
    .reset_index()
)

registro_missing.columns = [
    "quantidade_variaveis_ausentes",
    "quantidade_registros"
]

# Percentual
registro_missing["percentual_registros"] = (
    registro_missing["quantidade_registros"]
    / len(df)
    * 100
)

print(registro_missing.to_string(index=False))



# QUANTOS REGISTROS NÃO POSSUEM NENHUMA AUSÊNCIA

sem_ausencia = (df["quantidade_ausentes"] == 0).sum()

percentual_sem_ausencia = (
    sem_ausencia / len(df) * 100
)

print("\n=== REGISTROS SEM AUSÊNCIA ===")

print(f"Registros sem nenhuma ausência: {sem_ausencia:,}")
print(f"Percentual: {percentual_sem_ausencia:.2f}%")


#  QUANTOS REGISTROS POSSUEM 1, 2, 3... AUSÊNCIAS

print("\n=== DISTRIBUIÇÃO DE AUSÊNCIAS POR REGISTRO ===")

for _, row in registro_missing.iterrows():

    quantidade = int(row["quantidade_variaveis_ausentes"])
    registros = int(row["quantidade_registros"])
    percentual = row["percentual_registros"]

    print(
        f"{quantidade} variáveis ausentes: "
        f"{registros:,} registros "
        f"({percentual:.2f}%)"
    )



#  ESTATÍSTICAS RESUMIDAS DA AUSÊNCIA POR REGISTRO

print("\n=== ESTATÍSTICAS DE AUSÊNCIA POR REGISTRO ===")

print(
    df["quantidade_ausentes"].describe()
)

# GRÁFICO — AUSÊNCIA POR VARIÁVEL

plt.figure(figsize=(12, 8))

top = missing_summary.head(30)

plt.barh(
    top["variavel"][::-1],
    top["percentual_ausencia"][::-1]
)

plt.xlabel("Percentual de ausência (%)")
plt.ylabel("Variável")
plt.title("Variáveis com maior percentual de ausência")

plt.tight_layout()
plt.show()

#  GRÁFICO — DISTRIBUIÇÃO DE AUSÊNCIAS POR REGISTRO

plt.figure(figsize=(12, 6))

plt.bar(
    registro_missing["quantidade_variaveis_ausentes"],
    registro_missing["quantidade_registros"]
)

plt.xlabel("Quantidade de variáveis ausentes")
plt.ylabel("Quantidade de registros")
plt.title("Distribuição da quantidade de ausências por registro")

plt.tight_layout()
plt.show()