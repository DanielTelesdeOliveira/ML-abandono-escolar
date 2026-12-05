import os
from dotenv import load_dotenv
import pandas as pd
from sklearn.metrics import mutual_info_score

load_dotenv()

caminho_csv = os.getenv("dataset_filtrado_mapeado")
caminho_csv_normalizado = os.path.normpath(caminho_csv)
df = pd.read_csv(caminho_csv_normalizado, sep=';')
df_na = df.copy()
df_na = df_na.fillna("NULO")
df_na = df_na.fillna("BRANCO")

variaveis = [
    "Genero_Alunos",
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
    "Abandono_Escola",
]

matriz_mi = pd.DataFrame(
    0.0,
    index=variaveis,
    columns=variaveis,
)

for var1 in variaveis:
    for var2 in variaveis:
        dados = df_na[[var1, var2]].dropna()

        if var1 != var2:
            matriz_mi.loc[var1, var2] = mutual_info_score(
                dados[var1],
                dados[var2]
            )

variavel_investigada = "Genero_Alunos"

mi = matriz_mi[variavel_investigada]
mi = mi.sort_values(ascending=False)

print(mi)