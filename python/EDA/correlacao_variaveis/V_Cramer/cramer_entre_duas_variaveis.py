import os
from dotenv import load_dotenv
import pandas as pd
import numpy as np
from scipy.stats import chi2_contingency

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
df_cat = df[colunas_categoricas].fillna("BRANCO")

resultado = v_cramer(df_cat["Idade_Aluno"], df_cat["Idade_Inicio_Estudos"])
print(resultado)

resultado = v_cramer(df_cat["Tempo_Estudos_Fora"], df_cat["Tempo_Lazer"])
print("\n\n\n")
print(resultado)