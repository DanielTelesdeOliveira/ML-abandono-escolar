import pandas as pd
from dotenv import load_dotenv
import os
import numpy as np

load_dotenv() 

caminho_csv = os.getenv("dataset_filtrado_mapeado")
caminho_csv_normalizado = os.path.normpath(caminho_csv)

valores_idade = {
    '16 anos ou menos.': 16,
    '17 anos.': 17,
    '18 anos.': 18,
    '19 anos.': 19,
    '20 anos.': 20,
    '21 anos ou mais.': 21,
}

dataset = pd.read_csv(caminho_csv_normalizado, sep=';')

dataset = dataset.replace({
    'BRANCO': np.nan,
    'NULO': np.nan
})

dataset['Idade_Aluno'] = dataset['Idade_Aluno'].map(valores_idade)

dataset.to_csv('dataset_mapeado_NaN.csv', sep=';', index=False, encoding='utf-8-sig')