import os
from dotenv import load_dotenv
import pandas as pd

# Compara a distribuição percentual de uma variável antes e depois da imputação de valores ausentes
def comparar_distribuicao_imputacao(
    df_original,
    df_imputado,
    coluna
):

    original_observado = (
        df_original[coluna]
        .dropna()
        .value_counts(normalize=True)
        .mul(100)
    )

    final = (
        df_imputado[coluna]
        .value_counts(normalize=True)
        .mul(100)
    )

    resultado = pd.concat(
        [
            original_observado.rename("Original_observado"),
            final.rename("Após_imputação")
        ],
        axis=1
    )

    resultado["Diferença"] = (
        resultado["Após_imputação"]
        - resultado["Original_observado"]
    )

    return resultado

load_dotenv()

caminho_csv = os.getenv("dataset_NaN")
caminho_csv_normalizado = os.path.normpath(caminho_csv)
caminho_imputado = os.getenv("dataset_remocao_miceforest")
caminho_imputado_normalizado = os.path.normpath(caminho_imputado)

df = pd.read_csv(caminho_csv_normalizado, encoding="utf-8", sep=";")
df_imputado = pd.read_csv(caminho_imputado_normalizado, encoding="utf-8", sep=";")

resultados = comparar_distribuicao_imputacao(df, df_imputado, coluna="Tempo_Lazer")

print(resultados)