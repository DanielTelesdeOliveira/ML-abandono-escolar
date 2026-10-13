import os
from dotenv import load_dotenv
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.feature_selection import mutual_info_regression
from sklearn.preprocessing import LabelEncoder

load_dotenv()
caminho_csv = os.getenv("dataset_filtrado_mapeado")
caminho_csv_normalizado = os.path.normpath(caminho_csv)
df = pd.read_csv(caminho_csv_normalizado, sep=';')
df_mi = df.copy()

for col in df_mi.select_dtypes(include='object'):
    df_mi[col] = LabelEncoder().fit_transform(
        df_mi[col].astype(str)
    )

nomes_variaveis = {
    "Categoria_Ensino": "Categoria de ensino",
    "Categoria_Socioeconomica": "Nível socioeconomico",
    "Genero_Alunos": "Gênero dos Alunos",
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
    "Incentivo_Estudos_Pais": "Incentivo de estudos dos pais",
    "Incentivo_Presenca_Pais": "Incentivo de presença dos pais",
    "Incentivo_Estudos_Professores": "Incentivo de estudos dos professores",
    "Categoria_Ensino": "Categoria ensino",
    "Interesse_Ensino": "Interesse no ensino",
    "Motivacao_Estudos": "Motivação no ensino",
    "Reprovacao": "Reprovação",
    "Abandono_Escola": "Abandono escolar",
}

numericas = [
    'Categoria_Ensino',
    'Categoria_Socioeconomica'
]

categoricas = [
    c for c in df.columns
    if c not in numericas
]

resultado = pd.DataFrame(
    index=categoricas,
    columns=numericas
)

for cat in categoricas:

    for num in numericas:

        valor = mutual_info_regression(
            X=df_mi[[cat]],
            y=df_mi[num],
            random_state=42
        )[0]

        resultado.loc[cat, num] = valor

resultado = resultado.astype(float)

resultado.rename(
    index=nomes_variaveis,
    columns=nomes_variaveis,
    inplace=True
)

plt.figure(figsize=(8,10))

sns.heatmap(
    resultado,
    annot=True,
    fmt=".2f",
    cmap="YlGnBu"
)

plt.tight_layout()
plt.show()