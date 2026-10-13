import pandas as pd
from dotenv import load_dotenv
import os
import numpy as np

load_dotenv() 

caminho_csv = os.getenv("dataset_SP_path")
caminho_dicionario = os.getenv("dataset_dictionary_path")
caminho_csv_normalizado = os.path.normpath(caminho_csv)
caminho_dicionario_normalizado = os.path.normpath(caminho_dicionario)

def renomear_colunas(df, cols_antigas, cols_novas):
    mapeamento = dict(zip(cols_antigas, cols_novas))
    return df.rename(columns=mapeamento)

mapeamento_idade = {
    '16 anos ou menos.': 16,
    '17 anos.': 17,
    '18 anos.': 18,
    '19 anos.': 19,
    '20 anos.': 20,
    '21 anos ou mais.': 21,
    'Branco': np.nan,
    'Nulo': np.nan
}

cols_preencher = [
    'Variável',
    'Tipo',
    'Tamanho',
    'Código da Questão',
    'Descrição (texto da pergunta)'
]

colunas = ['TX_RESP_Q01',
                   'TX_RESP_Q08',            #Nome das colunas antes de alterar
                  'TX_RESP_Q09',
                  'TX_RESP_Q10c',
                  'TX_RESP_Q10e',
                  'TX_RESP_Q19',
                  'TX_RESP_Q20',
                  'TX_RESP_Q23i',
                  'TX_RESP_Q21e',
                  'TX_RESP_Q21d',
                  'TX_RESP_Q21c',
                  'TX_RESP_Q21a', 
                  'TX_RESP_Q23a', 
                  'TX_RESP_Q23b',
                  'TX_RESP_Q17',
                  'TX_RESP_Q14',
                  'ID_SERIE', 
                  'NU_TIPO_NIVEL_INSE',
                  'TX_RESP_Q02'
                  ]


colunas_novas = ['Genero_Alunos', 
                 'Escolaridade_Mae',         #Nome das colunas apos alterar os nomes 
                 'Escolaridade_Pai',
                 'Incentivo_Estudos_Pais',
                 'Incentivo_Presenca_Pais',
                 'Reprovacao',
                 'Abandono_Escola',
                 'Incentivo_Estudos_Professores',
                 'Tempo_Lazer',
                 'Tempo_Trabalho_Fora', 
                 'Tempo_Trabalho_Casa',
                 'Tempo_Estudos_Fora', 
                 'Interesse_Ensino',
                 'Motivacao_Estudos',
                 'Idade_Inicio_Estudos', 
                 'Tempo_Viagem_Escola',
                 'Categoria_Ensino',
                 'Categoria_Socioeconomica',
                 'Idade_Aluno'
                 ]


dataset = pd.read_csv(caminho_csv_normalizado, sep=';', usecols=colunas)                  

dataset = dataset.replace({
    '.': np.nan,
    '*': np.nan
})

df_dicionario = pd.read_csv(caminho_dicionario_normalizado, sep=';', skiprows=99)

df_dicionario[cols_preencher] = df_dicionario[cols_preencher].ffill()

mapas = {}

for var in df_dicionario['Variável'].unique():
    temp = df_dicionario[df_dicionario['Variável'] == var]
    
    mapa = dict(zip(temp['Código da opção de resposta'], 
                    temp['Texto da opção de resposta']))
    
    mapas[var] = mapa
    
for col in dataset.columns:
    if col in mapas:
        dataset[col] = dataset[col].map(mapas[col]).fillna(dataset[col])


dataset = renomear_colunas(dataset, colunas, colunas_novas)

dataset['Idade_Aluno'] = dataset['Idade_Aluno'].map(mapeamento_idade)

dataset.to_csv('dataset_mapeado_NaN.csv', sep=';', index=False, encoding='utf-8-sig')