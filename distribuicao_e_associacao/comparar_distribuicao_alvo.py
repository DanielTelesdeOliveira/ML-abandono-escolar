import os
from dotenv import load_dotenv
import pandas as pd

# Compara a distribuição de uma variável preditora em relação à variável-alvo
def comparar_preditora_com_alvo(
    df_original,
    df_imputado,
    variavel,
    target
):

    print("\nORIGINAL — APENAS VALORES OBSERVADOS")

    tabela_original = pd.crosstab(
        df_original[variavel],
        df_original[target],
        normalize="columns"
    ) * 100

    print(tabela_original.round(2))


    print("\nAPÓS IMPUTAÇÃO")

    tabela_imputada = pd.crosstab(
        df_imputado[variavel],
        df_imputado[target],
        normalize="columns"
    ) * 100

    print(tabela_imputada.round(2))

load_dotenv()

caminho_csv = os.getenv("dataset_NaN")
caminho_csv_normalizado = os.path.normpath(caminho_csv)
caminho_imputado = os.getenv("dataset_imputado_miceforest")
caminho_imputado_normalizado = os.path.normpath(caminho_imputado)


df = pd.read_csv(caminho_csv_normalizado, encoding="utf-8", sep=";")
df_imputado = pd.read_csv(caminho_imputado_normalizado, encoding="utf-8", sep=";")

comparar_preditora_com_alvo(df,df_imputado,"Tempo_Lazer","Abandono_Escola")