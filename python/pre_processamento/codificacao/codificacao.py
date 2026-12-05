from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OrdinalEncoder, OneHotEncoder
from ordens_ordinais import ordens_ordinais

import os
import pandas as pd
from dotenv import load_dotenv


from tipo_variaveis import (
    variaveis_nominais,
    variaveis_numericas_ordinais,
    variaveis_categoricas_ordinais,
    variaveis_binarias,
    variavel_alvo
)

load_dotenv()

caminho_csv = os.getenv("dataset_NaN")
caminho_csv_normalizado = os.path.normpath(caminho_csv)

df = pd.read_csv(caminho_csv_normalizado, encoding="utf-8", sep=";")

df["Categoria_Ensino"] = df["Categoria_Ensino"].map({
    12: "Tradicional",
    13: "Técnico",
})

categorias_ordinais = [
    ordens_ordinais[variavel]
    for variavel in variaveis_categoricas_ordinais
]

encoder_ordinal = OrdinalEncoder(
    categories=categorias_ordinais,
    handle_unknown="use_encoded_value",
    unknown_value=-1
)

encoder_onehot = OneHotEncoder(
    handle_unknown="ignore",
    sparse_output=False
)

preprocessador = ColumnTransformer(
    transformers=[
        (
            "ordinal",
            encoder_ordinal,
            variaveis_categoricas_ordinais
        ),

        (
            "nominal",
            encoder_onehot,
            variaveis_nominais
        ),

        (
            "binario",
            encoder_onehot,
            variaveis_binarias
        )
    ],

    # Não altera idade e nivel socioeconomico
    remainder="passthrough"
)


# Separa a variável-alvo
X = df.drop(columns=[variavel_alvo])

X_codificado = preprocessador.fit_transform(X)

nomes_colunas = preprocessador.get_feature_names_out()

df_codificado = pd.DataFrame(
    X_codificado,
    columns=nomes_colunas,
    index=X.index
)

df_codificado[variavel_alvo] = df[variavel_alvo].map({
    "Nunca.": 0,
    "Sim, uma vez.": 1,
    "Sim, duas vezes ou mais.": 1
})


df_codificado.to_csv(
    "datasetCodificadoTeste.csv",
    index=False,
    encoding="utf-8-sig",
    sep=";"
)