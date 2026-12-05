import os
from dotenv import load_dotenv
import pandas as pd
import statsmodels.api as sm
import numpy as np

load_dotenv() 

def regressao_logistica_mar(df, variavel_ausente, variaveis_observadas):
    # Indicador de ausência
    # 1 = ausente
    # 0 = observado

    indicador = f"{variavel_ausente}_ausente"

    dados = df.copy()

    dados[indicador] = (
        dados[variavel_ausente]
        .isna()
        .astype(int)
    )

    dados = dados[
        [indicador] + variaveis_observadas
    ].copy()

    dados = dados.dropna()

    y = dados[indicador]

    X = dados[variaveis_observadas]

    for variavel in variaveis_observadas:
        categorias = sorted(X[variavel].dropna().unique())

        print(f"{variavel}:")
        print(f"  Categoria de referência: {categorias[0]}")
        print(f"  Demais categorias: {categorias[1:]}")

    
    # One-Hot Encoding

    X = pd.get_dummies(
        X,
        columns=variaveis_observadas,
        drop_first=True,
        dtype=float
    )

    X = sm.add_constant(X)


    modelo = sm.Logit(y, X)

    resultado = modelo.fit()

    tabela = pd.DataFrame({
        "Variavel": resultado.params.index,
        "Coeficiente": resultado.params.values,
        "p_value": resultado.pvalues.values,
        "Odds_Ratio": np.exp(resultado.params.values)
    })

    return resultado, tabela

caminho_csv = os.getenv("dataset_NaN")
caminho_csv_normalizado = os.path.normpath(caminho_csv)

df = pd.read_csv(
    caminho_csv_normalizado,
    encoding="utf-8",
    sep=";"
)

df_regressao = df.copy()

variaveis_observadas = [
    "Tempo_Estudos_Fora",
    "Idade_Inicio_Estudos",
    "Tempo_Lazer",
    "Escolaridade_Mae",
]

resultado, tabela = regressao_logistica_mar(
    df_regressao,
    variavel_ausente="Reprovacao",
    variaveis_observadas=variaveis_observadas
)

print(tabela)