import os
from dotenv import load_dotenv
import pandas as pd
import numpy as np
from scipy.stats import chi2_contingency

def v_cramer(x, y):

    tabela = pd.crosstab(x, y)

    chi2 = chi2_contingency(
        tabela,
        correction=False
    )[0]

    n = tabela.values.sum()

    phi2 = chi2 / n

    r, k = tabela.shape

    return np.sqrt(
        phi2 / min(k - 1, r - 1)
    )

# Avalia o V de Cramer entre uma variável preditora e uma variável-alvo em diferentes conjuntos de dados
def avaliar_v_por_tipo_imputacao(
    df_original,
    df_imputado,
    df_completo,
    variavel,
    target
):

    observados = df_original[variavel].notna()
    imputados = df_original[variavel].isna()


    v_original = v_cramer(
        df_original.loc[observados, variavel],
        df_original.loc[observados, target]
    )


    v_imputados = v_cramer(
        df_imputado.loc[imputados, variavel],
        df_imputado.loc[imputados, target]
    )


    v_final = v_cramer(
        df_completo[variavel],
        df_completo[target]
    )


    return {
        "Variável": variavel,
        "V_observados_original": v_original,
        "V_apenas_imputados": v_imputados,
        "V_final": v_final,
        "Percentual_imputado": imputados.mean() * 100
    }

variaveis_imputacao = [
    "Reprovacao",
    "Idade_Inicio_Estudos",
    "Tempo_Estudos_Fora",
    "Tempo_Lazer"
]


load_dotenv()

caminho_csv = os.getenv("dataset_NaN")
caminho_csv_normalizado = os.path.normpath(caminho_csv)
caminho_imputado = os.getenv("dataset_miceforest")
caminho_imputado_normalizado = os.path.normpath(caminho_imputado)
caminho_df_completo = os.getenv("dataset_imputado")
caminho_df_completo_normalizado = os.path.normpath(caminho_df_completo)

# Carregando dataset
df = pd.read_csv(caminho_csv_normalizado, encoding="utf-8", sep=";")
df_imputado = pd.read_csv(caminho_imputado_normalizado, encoding="utf-8", sep=";")
df_completo = pd.read_csv(caminho_df_completo_normalizado, encoding="utf-8", sep=";")
resultados = []

for variavel in variaveis_imputacao:

    resultado = avaliar_v_por_tipo_imputacao(
        df_original=df,
        df_imputado=df_imputado,
        df_completo=df_completo,
        variavel=variavel,
        target="Abandono_Escola"
    )

    resultados.append(resultado)


df_resultados = pd.DataFrame(resultados)

print(df_resultados)