import os
from dotenv import load_dotenv
import pandas as pd

load_dotenv() 

caminho_csv = os.getenv("dataset_NaN")
caminho_csv_normalizado = os.path.normpath(caminho_csv)

df = pd.read_csv(caminho_csv_normalizado, encoding="utf-8", sep=";")

# Cria uma matriz de indicadores de ausência
# 1 - ausente
# 0 - preenchido
indicadores_ausencia = df.isna().astype(int)

indicadores_ausencia.columns = [
    f"{col}_indicador" for col in indicadores_ausencia.columns
]

print(indicadores_ausencia.head())

indicadores_ausencia.to_csv(
    "indicadores_ausencia.csv",
    index=False,
    encoding="utf-8-sig",
    sep=";"
)