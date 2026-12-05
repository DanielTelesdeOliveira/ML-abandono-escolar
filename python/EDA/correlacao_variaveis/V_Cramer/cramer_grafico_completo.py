import os
from dotenv import load_dotenv
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt

from scipy.stats import chi2_contingency

load_dotenv()

dataset_name = "dataset_imputado"
caminho_csv = os.getenv(dataset_name)
caminho_csv_normalizado = os.path.normpath(caminho_csv)
df = pd.read_csv(caminho_csv_normalizado, sep=';')

df["Categoria_Socioeconomica"] = (
    df["Categoria_Socioeconomica"]
    .astype("category")
)

#Renomeação das variáveis
nomes_variaveis = {
    "Genero_Alunos": "Gênero",
    "Categoria_Socioeconomica": "Nível socioeconômico",
    "Idade_Aluno": "Idade",
    "Idade_Inicio_Estudos": "Idade que ingressou na escola",
    "Escolaridade_Mae": "Escolaridade da mãe",
    "Escolaridade_Pai": "Escolaridade do pai",
    "Tempo_Viagem_Escola": "Tempo de viagem",
    "Tempo_Estudos_Fora": "Tempo de estudos fora de casa",
    "Tempo_Trabalho_Casa": "Tempo de trabalho em casa",
    "Tempo_Trabalho_Fora": "Tempo de trabalho fora de casa",
    "Tempo_Lazer": "Tempo para lazer",
    "Incentivo_Estudos_Pais": "Incentivo a estudar dos pais",
    "Incentivo_Presenca_Pais": "Incentivo a comparecer dos pais",
    "Incentivo_Estudos_Professores": "Incentivo a estudar dos professores",
    "Interesse_Ensino": "Interesse no ensino",
    "Motivacao_Estudos": "Motivação no ensino",
    "Reprovacao": "Reprovação",
    "Abandono_Escola": "Abandono escolar",
    "Categoria_Socioeconomica": "Nível socioeconomico",
}

def v_cramer(x, y):
    tabela = pd.crosstab(x, y)

    if tabela.shape[0] < 2 or tabela.shape[1] < 2:
        return np.nan

    chi2 = chi2_contingency(tabela)[0]
    n = tabela.sum().sum()

    return np.sqrt(
        chi2 / (n * (min(tabela.shape) - 1))
    )

colunas_categoricas = df.select_dtypes(
    include=["object", "category"]
).columns

df_cat = df[colunas_categoricas].fillna("NULO")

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
            matriz.loc[col1, col2] = v_cramer(
                df_cat[col1],
                df_cat[col2]
            )

matriz.rename(
    index=nomes_variaveis,
    columns=nomes_variaveis,
    inplace=True
)

matriz = matriz.sort_index().sort_index(axis=1)

plt.figure(figsize=(14, 10))

sns.heatmap(
    matriz,
    annot=True,
    fmt=".2f",
    cmap="YlGnBu"
)

plt.tight_layout()
plt.show()