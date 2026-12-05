
import os
from dotenv import load_dotenv
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import mutual_info_score

load_dotenv()

caminho_csv = os.getenv("dataset_filtrado_mapeado")
caminho_csv_normalizado = os.path.normpath(caminho_csv)

df = pd.read_csv(caminho_csv_normalizado, sep=';')

variavel_alvo = "Reprovacao"

variaveis = [
    "Genero_Alunos",
    "Categoria_Socioeconomica",
    "Categoria_Ensino",
    "Idade_Aluno",
    "Idade_Inicio_Estudos",
    "Escolaridade_Mae",
    "Escolaridade_Pai",
    "Tempo_Viagem_Escola",
    "Tempo_Estudos_Fora",
    "Tempo_Trabalho_Casa",
    "Tempo_Trabalho_Fora",
    "Tempo_Lazer",
    "Incentivo_Estudos_Pais",
    "Incentivo_Presenca_Pais",
    "Incentivo_Estudos_Professores",
    "Interesse_Ensino",
    "Motivacao_Estudos",
    "Reprovacao",
    "Abandono_Escola",
]

# Remove duplicatas e exclui a variável-alvo da lista
variaveis = [
    var for var in dict.fromkeys(variaveis)
    if var != variavel_alvo
]

nomes_variaveis = {
    "Genero_Alunos": "Gênero",
    "Categoria_Socioeconomica": "Nível socioeconômico",
    "Categoria_Ensino": "Tipo de ensino",
    "Idade_Aluno": "Idade",
    "Idade_Inicio_Estudos": "Idade que ingressou na escola",
    "Escolaridade_Mae": "Escolaridade da mãe",
    "Escolaridade_Pai": "Escolaridade do pai",
    "Tempo_Viagem_Escola": "Tempo de viagem",
    "Tempo_Estudos_Fora": "Tempo de estudos fora da escola",
    "Tempo_Trabalho_Casa": "Tempo de trabalho em casa",
    "Tempo_Trabalho_Fora": "Tempo de trabalho fora de casa",
    "Tempo_Lazer": "Tempo para lazer",
    "Incentivo_Estudos_Pais": "Incentivo a estudar dos pais",
    "Incentivo_Presenca_Pais": "Incentivo a comparecer dos pais",
    "Incentivo_Estudos_Professores": "Incentivo a estudar dos professores",
    "Interesse_Ensino": "Interesse no ensino",
    "Motivacao_Estudos": "Motivação no ensino",
    "Reprovacao": "Reprovação",
    "Abandono_Escola": "Abandono escolar"
}

# Verifica se todas as colunas necessárias existem
colunas_necessarias = [variavel_alvo] + variaveis
colunas_ausentes = [
    col for col in colunas_necessarias
    if col not in df.columns
]

if colunas_ausentes:
    raise ValueError(
        f"Colunas não encontradas no dataset: {colunas_ausentes}"
    )

df_na = df[colunas_necessarias].copy()
df_na = df_na.fillna("NULO")

# Converte os valores para strings para que o cálculo seja consistente
#  tanto para variáveis categóricas quanto numéricas.
df_na = df_na.astype(str)

resultados = []

for variavel in variaveis:

    mi = mutual_info_score(
        df_na[variavel_alvo],
        df_na[variavel]
    )

    resultados.append({
        "Variavel": variavel,
        "Informacao_Mutua": mi
    })

df_mi = pd.DataFrame(resultados)

df_mi = df_mi.sort_values(
    by="Informacao_Mutua",
    ascending=False
).reset_index(drop=True)

df_mi["Nome"] = df_mi["Variavel"].map(nomes_variaveis)

print("\nINFORMAÇÃO MÚTUA COM A VARIÁVEL-ALVO")
print("=" * 65)

print(
    df_mi[["Nome", "Informacao_Mutua"]].to_string(
        index=False,
        formatters={
            "Informacao_Mutua": lambda x: f"{x:.6f}"
        }
    )
)

# CONSTRUÇÃO DO HEATMAP

# Uma coluna para a variável-alvo e uma linha por variável explicativa
heatmap_data = df_mi.set_index("Nome")[["Informacao_Mutua"]]

altura = max(6, len(df_mi) * 0.48)

plt.figure(figsize=(7, altura))

sns.heatmap(
    heatmap_data,
    annot=True,
    fmt=".4f",
    cmap="Blues",
    linewidths=0.5,
    vmin=0,
    cbar=True,
#    cbar_kws={
#        "label": "Informação Mútua"
#    },
    annot_kws={
        "size": 10
    }
)

#plt.xlabel("Variável-alvo", fontsize=11)

plt.ylabel("Variável", fontsize=11)

plt.xticks(
    [0.5],
    ["Reprovação"],
    rotation=0
)

plt.yticks(rotation=0)

plt.tight_layout()
plt.show()