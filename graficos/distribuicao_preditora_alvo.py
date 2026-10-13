import pandas as pd
import matplotlib.pyplot as plt
from dotenv import load_dotenv
import seaborn as sns
import os

load_dotenv()

caminho_csv = os.getenv("dataset_filtrado_mapeado")
caminho_csv_normalizado = os.path.normpath(caminho_csv)

dataset = pd.read_csv(
    caminho_csv_normalizado,
    sep=';'
)

dataset_filtrado = dataset[
    dataset['Idade_Aluno'].notna() &
    dataset['Abandono_Escola'].notna() &
    (dataset['Idade_Aluno'] != 'BRANCO') &
    (dataset['Idade_Aluno'] != 'NULO') &
    (dataset['Abandono_Escola'] != 'BRANCO') &
    (dataset['Abandono_Escola'] != 'NULO')
]

tabela = pd.crosstab(
    dataset_filtrado['Idade_Aluno'],
    dataset_filtrado['Abandono_Escola'],
    normalize='index'
) * 100

#tabela = tabela.sort_values(by='Nunca.',ascending=False)

tabela_long = (
    tabela
    .reset_index()
    .melt(
        id_vars='Idade_Aluno',
        var_name='Abandono_Escola',
        value_name='Percentual'
    )
)

#tabela_long['Idade_Aluno'] = pd.Categorical(
#    tabela_long['Idade_Aluno'],
#    categories=order_y,
#    ordered=True
#)

#fig, ax = plt.subplots(figsize=(12, 3))
fig, ax = plt.subplots(figsize=(12, 5))

#order_y = [
#    'Reprovei duas vezes ou mais.',
#    'Reprovei uma vez.',
#    'Nunca reprovei.',
#    'Não uso meu tempo para isso.'
#]

order_y = [
    '21 anos ou mais.',
    '20 anos.',
    '19 anos.',
    '18 anos.',
    '17 anos.',
    '16 anos ou menos.',
    'Não preenchido.'
]

#order_y = [
#    'Mais de 2 horas.',
#    'Entre 1 e 2 horas.',
#    'Menos de 1 hora.',
#    'Não uso meu tempo para isso.'
#]

sns.barplot(
    data=tabela_long,
    y='Idade_Aluno',
    x='Percentual',
    hue='Abandono_Escola',
    order=order_y,
    hue_order=['Nunca.',
        'Sim, uma vez.',
        'Sim, duas vezes ou mais.'],
    ax=ax
)

# Espaço extra à direita para os rótulos
ax.set_xlim(
    0,
    tabela_long['Percentual'].max() * 1.15
)

# Exibe percentual ao final de cada barra
for container in ax.containers:
    for barra in container:

        largura = barra.get_width()

        ax.text(
            largura + tabela_long['Percentual'].max() * 0.01,
            barra.get_y() + barra.get_height() / 2,
            f'{largura:.1f}%',
            va='center'
        )

# Remove bordas desnecessárias
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)

ax.grid(
    axis='x',
    linestyle='--',
    alpha=0.4
)

ax.set_xlabel('Quantidade de alunos (%)')
ax.set_ylabel('Idade')

ax.legend(
    title='Abandono Escolar',
    bbox_to_anchor=(1.02, 1),
    loc='upper left'
)

plt.tight_layout()
plt.show()
