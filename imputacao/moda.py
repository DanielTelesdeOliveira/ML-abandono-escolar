import os
import pandas as pd
from dotenv import load_dotenv
from sklearn.impute import SimpleImputer

load_dotenv()
caminho_csv = os.getenv("dataset_miceforest")
caminho_csv_normalizado = os.path.normpath(caminho_csv)

df = pd.read_csv(caminho_csv_normalizado, encoding="utf-8", sep=";")
df_imputado = df.copy()

imputador_categorias = SimpleImputer(strategy="most_frequent")

variaveis_categoricas_ausentes = [
    'Escolaridade_Mae',          
    'Escolaridade_Pai',
    'Incentivo_Estudos_Pais',
    'Incentivo_Presenca_Pais',
    'Incentivo_Estudos_Professores',
    'Tempo_Trabalho_Fora', 
    'Tempo_Trabalho_Casa', 
    'Interesse_Ensino',
    'Motivacao_Estudos',
    'Tempo_Viagem_Escola',
    'Idade_Aluno'
]

df_imputado[variaveis_categoricas_ausentes] = imputador_categorias.fit_transform(
    df_imputado[variaveis_categoricas_ausentes]
)

df_imputado.to_csv(
    "dataset_completo.csv",
    index=False,
    encoding="utf-8-sig",
    sep=';'
)

