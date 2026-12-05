import os
from dotenv import load_dotenv
import pandas as pd
import miceforest as mf

# Cria schema de variáveis
def criar_variable_schema(variaveis_imputacao, variaveis_auxiliares):

    variable_schema = {}

    for variavel in variaveis_imputacao:

        variable_schema[variavel] = (
            variaveis_auxiliares[variavel]
        )

    return variable_schema


load_dotenv()


caminho_csv = os.getenv("dataset_NaN")
caminho_csv_normalizado = os.path.normpath(caminho_csv)


df = pd.read_csv(caminho_csv_normalizado, encoding="utf-8", sep=";")

variaveis_categoricas = [
    "Reprovacao",
    "Tempo_Estudos_Fora",
    "Tempo_Lazer",
    "Tempo_Viagem_Escola",
    "Incentivo_Estudos_Pais",
    "Genero_Alunos",
    "Idade_Inicio_Estudos",
    "Categoria_Socioeconomica"
]


# Variáveis que serão imputadas
variaveis_imputacao = [
    "Reprovacao",
    "Idade_Inicio_Estudos",
    "Tempo_Estudos_Fora",
    "Tempo_Lazer"
]

# Variáveis auxiliares para cada imputação
variaveis_auxiliares = {
    "Reprovacao": [
        "Idade_Inicio_Estudos",
        "Categoria_Socioeconomica",
        "Tempo_Estudos_Fora",
        "Tempo_Lazer"
    ],

    "Idade_Inicio_Estudos": [
        "Reprovacao",
        "Tempo_Estudos_Fora",
        "Incentivo_Estudos_Pais",
        "Tempo_Lazer"
    ],

    "Tempo_Estudos_Fora": [
        "Reprovacao",
        "Tempo_Viagem_Escola",
        "Tempo_Lazer",
        "Incentivo_Estudos_Pais"
    ],

    "Tempo_Lazer": [
        "Reprovacao",
        "Tempo_Viagem_Escola",
        "Tempo_Estudos_Fora",
        "Genero_Alunos"
    ]
}

variable_schema = criar_variable_schema(variaveis_imputacao, variaveis_auxiliares)

df_imputado = df.copy()

for col in variaveis_categoricas:
    df_imputado[col] = (df_imputado[col].astype("category"))

kernel = mf.ImputationKernel(
    data=df_imputado,
    variable_schema=variable_schema,
    num_datasets=5,
    random_state=42
)

kernel.mice(iterations=5)

df_mice = kernel.complete_data(
    dataset=4
)

df_mice.to_csv("dataset_imputado_miceforest.csv", index=False, encoding="utf-8-sig",sep=";")