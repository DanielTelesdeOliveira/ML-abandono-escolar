import os
from dotenv import load_dotenv
import pandas as pd
import matplotlib.pyplot as plt
#import numpy as np

load_dotenv() 

caminho_csv = os.getenv("dataset_filtrado_mapeado")
caminho_csv_normalizado = os.path.normpath(caminho_csv)

dataset = pd.read_csv(caminho_csv_normalizado, sep=';')

# Selecionar a variável-alvo
variavel = 'Abandono_Escola'

# Desconsiderar registros sem resposta
dados = dataset[variavel].dropna()

# Definir a ordem das categorias
ordem = [
    'Nunca.',
    'Sim, uma vez.',
    'Sim, duas vezes ou mais.'
]

contagem = dados.value_counts().reindex(ordem, fill_value=0)

# Renomear categorias para exibição no gráfico
contagem = contagem.rename({
    'Nunca.': 'Nunca',
    'Sim, uma vez.': 'Uma vez',
    'Sim, duas vezes ou mais.': 'Duas vezes ou mais'
})

# Calcular os percentuais considerando apenas respostas válidas
percentuais = contagem / contagem.sum() * 100

# Configurar o gráfico
fig, ax = plt.subplots(figsize=(10, 6))

cores = ['#5682A6', '#D9A21B', '#E57373']

barras = ax.bar(
    contagem.index,
    contagem.values,
    color=cores,
    width=0.65
)

# Adicionar quantidade e percentual acima das barras
for barra, quantidade, percentual in zip(
    barras,
    contagem.values,
    percentuais.values
):
    altura = barra.get_height()

    ax.annotate(
        f'{quantidade:,.0f}'.replace(',', '.') +
        f'\n({percentual:.1f}%)'.replace('.', ','),
        xy=(barra.get_x() + barra.get_width() / 2, altura),
        xytext=(0, 5),
        textcoords='offset points',
        ha='center',
        va='bottom',
        fontsize=10,
        fontweight='bold'
    )

# Títulos e rótulos
ax.set_xlabel('Histórico de abandono escolar', fontsize=11)
ax.set_ylabel('Quantidade de Alunos', fontsize=11)

# Grade horizontal
ax.grid(axis='y', linestyle='-', alpha=0.35)
ax.set_axisbelow(True)

# Remover bordas superiores e laterais
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)

# Ajustar limite superior para acomodar os rótulos
ax.set_ylim(0, contagem.max() * 1.15)

plt.tight_layout()

plt.show()