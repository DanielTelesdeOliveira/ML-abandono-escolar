import pandas as pd
from dotenv import load_dotenv
import os
import numpy as np

load_dotenv() 

caminho_csv = os.getenv("dataset_original")
caminho_dicionario = os.getenv("dataset_dictionary_path")
caminho_csv_normalizado = os.path.normpath(caminho_csv)
caminho_dicionario_normalizado = os.path.normpath(caminho_dicionario)

def renomear_colunas(df, cols_antigas, cols_novas):
    mapeamento = dict(zip(cols_antigas, cols_novas))
    return df.rename(columns=mapeamento)

nome_original_colunas = ['TX_RESP_Q01',
                   'TX_RESP_Q08',            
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


novos_nomes_colunas = ['Genero_Alunos', 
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

cols_preencher = [
    'Variável',
    'Tipo',
    'Tamanho',
    'Código da Questão',
    'Descrição (texto da pergunta)'
]

colunas_filtro = nome_original_colunas + ['IN_PUBLICA', 'ID_UF']
dataset = pd.read_csv(caminho_csv_normalizado, sep=';', usecols=colunas_filtro)                  
df_filtrado = dataset[(dataset["IN_PUBLICA"] == 1) & (dataset["ID_UF"] == 35)].copy()
df_filtrado = df_filtrado.drop(columns=['IN_PUBLICA', 'ID_UF'])

df_filtrado = df_filtrado.replace({
    np.nan: 'NULO',
    '.': 'BRANCO',
    '*': 'NULO'
})

df_dicionario = pd.read_csv(caminho_dicionario_normalizado, sep=';', skiprows=99)

df_dicionario[cols_preencher] = df_dicionario[cols_preencher].ffill()

mapas = {}

for var in df_dicionario['Variável'].unique():
    temp = df_dicionario[df_dicionario['Variável'] == var]
    
    mapa = dict(zip(temp['Código da opção de resposta'], 
                    temp['Texto da opção de resposta']))
    
    mapas[var] = mapa
    
for col in df_filtrado.columns:
    if col in mapas:
        df_filtrado[col] = df_filtrado[col].map(mapas[col]).fillna(df_filtrado[col])

df_filtrado = renomear_colunas(df_filtrado, nome_original_colunas, novos_nomes_colunas)

df_filtrado.to_csv('dataset_mapeado_filtrado.csv', sep=';', index=False, encoding='utf-8-sig')