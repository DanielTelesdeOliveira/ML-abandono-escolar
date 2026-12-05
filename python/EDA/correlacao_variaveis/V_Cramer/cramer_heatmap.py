import os
from dotenv import load_dotenv

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from scipy.stats.contingency import association


load_dotenv()

variavel_investigada = "Reprovação"

VALOR_NULO = "NULO"

caminho_csv = os.getenv("dataset_filtrado_mapeado")

if not caminho_csv:
    raise ValueError(
        "A variável 'caminho_csv' "
        "não foi encontrada no arquivo .env."
    )

caminho_csv_normalizado = os.path.normpath(caminho_csv)

df = pd.read_csv(
    caminho_csv_normalizado,
    sep=";"
)

colunas_categoricas = [
    "Genero_Alunos",
    "Categoria_Socioeconomica",
    "Categoria_Ensino",
    "Idade_Aluno",
    "Idade_Inicio_Estudos",
    "Escolaridade_Mae",
    "Escolaridade_Pai",
    "Tempo_Viagem_Escola",
    "Tempo_Estudos_Fora",
    "Tempo_Trabalho_Casa",
    "Tempo_Trabalho_Fora",
    "Tempo_Lazer",
    "Incentivo_Estudos_Pais",
    "Incentivo_Presenca_Pais",
    "Incentivo_Estudos_Professores",
    "Interesse_Ensino",
    "Motivacao_Estudos",
    "Reprovacao",
    "Abandono_Escola"
]

colunas_ausentes = [
    coluna
    for coluna in colunas_categoricas
    if coluna not in df.columns
]

if colunas_ausentes:

    raise ValueError(
        "As seguintes colunas não foram encontradas no dataset:\n"
        + "\n".join(
            f"- {coluna}"
            for coluna in colunas_ausentes
        )
    )

for coluna in colunas_categoricas:

    df[coluna] = df[coluna].astype("category")

nomes_variaveis = {

    "Genero_Alunos":
        "Gênero",

    "Categoria_Socioeconomica":
        "Nível socioeconômico",

    "Categoria_Ensino":
        "Tipo de ensino",

    "Idade_Aluno":
        "Idade",

    "Idade_Inicio_Estudos":
        "Idade que ingressou na escola",

    "Escolaridade_Mae":
        "Escolaridade da mãe",

    "Escolaridade_Pai":
        "Escolaridade do pai",

    "Tempo_Viagem_Escola":
        "Tempo de viagem",

    "Tempo_Estudos_Fora":
        "Tempo de estudos fora da escola",

    "Tempo_Trabalho_Casa":
        "Tempo de trabalho em casa",

    "Tempo_Trabalho_Fora":
        "Tempo de trabalho fora de casa",

    "Tempo_Lazer":
        "Tempo para lazer",

    "Incentivo_Estudos_Pais":
        "Incentivo a estudar dos pais",

    "Incentivo_Presenca_Pais":
        "Incentivo a comparecer dos pais",

    "Incentivo_Estudos_Professores":
        "Incentivo a estudar dos professores",

    "Interesse_Ensino":
        "Interesse no ensino",

    "Motivacao_Estudos":
        "Motivação no ensino",

    "Reprovacao":
        "Reprovação",

    "Abandono_Escola":
        "Abandono escolar"
}

# TRATAMENTO DOS VALORES AUSENTES

df_cat = df[colunas_categoricas].copy()

# Converte temporariamente para object para permitir
# a utilização de "NULO" como categoria.
df_cat = df_cat.astype("object")

df_cat = df_cat.fillna(VALOR_NULO)

def calcular_v_cramer(x, y):

    tabela_contingencia = pd.crosstab(
        x,
        y
    )

    if tabela_contingencia.shape[0] < 2:
        return np.nan

    if tabela_contingencia.shape[1] < 2:
        return np.nan

    v_cramer = association(
        tabela_contingencia,
        method="cramer"
    )

    return v_cramer

matriz = pd.DataFrame(
    np.zeros(
        (
            len(colunas_categoricas),
            len(colunas_categoricas)
        )
    ),
    index=colunas_categoricas,
    columns=colunas_categoricas
)

for col1 in colunas_categoricas:

    for col2 in colunas_categoricas:

        if col1 == col2:

            matriz.loc[col1, col2] = 1.0

        else:

            matriz.loc[col1, col2] = calcular_v_cramer(
                df_cat[col1],
                df_cat[col2]
            )

matriz.rename(
    index=nomes_variaveis,
    columns=nomes_variaveis,
    inplace=True
)

if variavel_investigada not in matriz.columns:

    raise ValueError(
        f"A variável '{variavel_investigada}' "
        "não foi encontrada na matriz.\n\n"
        "Variáveis disponíveis:\n"
        + "\n".join(
            f"- {variavel}"
            for variavel in matriz.columns
        )
    )

cramer_variavel = matriz[
    [variavel_investigada]
].copy()



cramer_variavel = cramer_variavel.drop(
    variavel_investigada,
    errors="ignore"
)

cramer_variavel = cramer_variavel.sort_values(
    by=variavel_investigada,
    ascending=False
)

# RESULTADOS

print("=" * 90)
print("V DE CRAMÉR — VARIÁVEL INVESTIGADA")
print("=" * 90)

print(
    f"\nVariável investigada: {variavel_investigada}\n"
)

print(
    cramer_variavel.to_string(
        float_format=lambda x: f"{x:.4f}"
    )
)

# HEATMAP

plt.figure(
    figsize=(7, 11)
)

sns.heatmap(
    cramer_variavel,

    annot=True,

    fmt=".3f",

    cmap="Blues",

    vmin=0,
    vmax=1,

    linewidths=0.5,

    annot_kws = {"color": "black"},
)


plt.ylabel(
    "Variável"
)

plt.xticks(
    rotation=0
)

plt.yticks(
    rotation=0
)

plt.tight_layout()

plt.show()