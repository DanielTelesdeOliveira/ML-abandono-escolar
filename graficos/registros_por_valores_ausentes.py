
import os
import pandas as pd
import matplotlib.pyplot as plt
from dotenv import load_dotenv

load_dotenv()

caminho_dataset = os.getenv("dataset_NaN")

df = pd.read_csv(
    caminho_dataset,
    sep=";",
    encoding="utf-8"
)

ausentes_por_registro = df.isna().sum(axis=1)

# Conta quantos registros possuem cada quantidade de ausências
dados_ausentes = (
    ausentes_por_registro
    .value_counts()
    .sort_index()
)

quantidade_variaveis_ausentes = dados_ausentes.index.tolist()
quantidade_registros = dados_ausentes.values.tolist()

plt.figure(figsize=(20, 7))

barras = plt.bar(
    quantidade_variaveis_ausentes,
    quantidade_registros
)

plt.xlabel(
    "Quantidade de variáveis ausentes por registro",
    fontsize=12
)

plt.ylabel(
    "Quantidade de registros",
    fontsize=12
)

plt.xticks(quantidade_variaveis_ausentes)

plt.grid(
    axis="y",
    linestyle="--",
    alpha=0.5
)

for barra, valor in zip(barras, quantidade_registros):
    plt.text(
        barra.get_x() + barra.get_width() / 2,
        barra.get_height(),
        f"{valor:,}".replace(",", "."),
        ha="center",
        va="bottom",
        fontsize=8
    )

plt.tight_layout()
plt.show()