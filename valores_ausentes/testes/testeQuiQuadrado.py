import os
from dotenv import load_dotenv
import pandas as pd
import numpy as np
from scipy.stats import chi2_contingency
from statsmodels.stats.multitest import multipletests

load_dotenv() 

caminho_csv = os.getenv("dataset_NaN")
caminho_csv_normalizado = os.path.normpath(caminho_csv)

caminho_csv_indicador_ausencia = os.getenv("dataset_indicador_ausencia")
caminho_csv_indicador_ausencia_normalizado = os.path.normpath(caminho_csv_indicador_ausencia)

df = pd.read_csv(
    caminho_csv_normalizado,
    encoding="utf-8",
    sep=";"
)

df_indicadores = pd.read_csv(
    caminho_csv_indicador_ausencia_normalizado,
    encoding="utf-8",
    sep=";"
)

def calcularQuiQuadrado(x, y):
    tabela = pd.crosstab(x, y)

    chi2, p, gl, esperados = chi2_contingency(tabela)

    resultado = {
        "variavel": y.name,
        "qui_quadrado": chi2,
        "valor_p": p,
        "grau_liberdade": gl,
        "valores_esperados": esperados,
    }

    return resultado

indicador_abandono = df_indicadores["Abandono_Escola_indicador"]

reprovacao = df["Reprovacao"]
idade_inicio_estudos = df["Idade_Inicio_Estudos"]
tempo_estudos_fora_casa = df["Tempo_Estudos_Fora"]
tempo_lazer = df["Tempo_Lazer"]
genero = df["Genero_Alunos"]
interesse_ensino = df["Interesse_Ensino"]
motivacao = df["Motivacao_Estudos"]


qui_quadrados = []

qui_quadrados.append(
    calcularQuiQuadrado(
        indicador_abandono,
        reprovacao
    )
)

qui_quadrados.append(
    calcularQuiQuadrado(
        indicador_abandono,
        idade_inicio_estudos
    )
)

qui_quadrados.append(
    calcularQuiQuadrado(
        indicador_abandono,
        tempo_estudos_fora_casa
    )
)

qui_quadrados.append(
    calcularQuiQuadrado(
        indicador_abandono,
        tempo_lazer
    )
)

qui_quadrados.append(
    calcularQuiQuadrado(
        indicador_abandono,
        genero
    )
)

qui_quadrados.append(
    calcularQuiQuadrado(
        indicador_abandono,
        interesse_ensino
    )
)

qui_quadrados.append(
    calcularQuiQuadrado(
        indicador_abandono,
        motivacao
    )
)

df_qui_quadrado = pd.DataFrame(qui_quadrados)

# Remove a matriz de valores esperados da tabela principal
df_qui_quadrado = df_qui_quadrado.drop(
    columns=["valores_esperados"]
)

df_qui_quadrado = df_qui_quadrado.rename(
    columns={
        "variavel": "Variável",
        "qui_quadrado": "Qui-quadrado",
        "grau_liberdade": "Graus de liberdade",
        "valor_p": "p-valor",
    }
)

# Qui-quadrado
df_qui_quadrado["Qui-quadrado"] = (
    df_qui_quadrado["Qui-quadrado"]
    .map(
        lambda x: f"{x:.6f}".replace(".", ",")
    )
)

def formatar_p_valor(x):

    if x >= 0.0000000001:
        return f"{x:.10f}".replace(".", ",")

    # Utiliza notação científica 
    return f"{x:.4e}".replace(".", ",")


df_qui_quadrado["p-valor"] = (
    df_qui_quadrado["p-valor"]
    .map(formatar_p_valor)
)

print("\n")
print("=" * 100)
print("TESTE QUI-QUADRADO")
print("=" * 100)

print(
    df_qui_quadrado.to_string(index=False)
)

print("=" * 100)