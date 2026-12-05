import os
from dotenv import load_dotenv
import pandas as pd
import numpy as np
from scipy.stats.contingency import association

load_dotenv()

caminho_csv = os.getenv("dataset_filtrado_mapeado")
caminho_csv_normalizado = os.path.normpath(caminho_csv)
df = pd.read_csv(caminho_csv_normalizado, sep=';')

df["Categoria_Socioeconomica"] = (
    df["Categoria_Socioeconomica"]
    .astype("category")
)

nomes_variaveis = {
    "Genero_Alunos": "Gênero",
    "Categoria_Socioeconomica": "Nível socioeconômico",
    "Idade_Aluno": "Idade",
    "Idade_Inicio_Estudos": "Idade que ingressou na escola",
    "Escolaridade_Mae": "Escolaridade da mãe",
    "Escolaridade_Pai": "Escolaridade do pai",
    "Tempo_Viagem_Escola": "Tempo de viagem",
    "Tempo_Estudos_Fora": "Tempo de estudos fora da escola",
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
}

def calcular_v_cramer(x, y):
    tabela = pd.crosstab(x, y)

    tabela_contigencia = pd.crosstab(x, y)
    v_cramer = association(tabela_contigencia, method='cramer')
    return v_cramer


colunas_categoricas = df.select_dtypes(
    include=["object", "category"]
).columns

df_cat = df[colunas_categoricas].fillna("NULO")
df_cat = df[colunas_categoricas].fillna("BRANCO")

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

matriz = matriz.sort_index().sort_index(axis=1)

variavel_investigada = "Gênero"

np.set_printoptions(threshold=np.inf)

cramer_matriz = matriz[variavel_investigada]

cramer_matriz = cramer_matriz.sort_values(ascending=False)

print(cramer_matriz)