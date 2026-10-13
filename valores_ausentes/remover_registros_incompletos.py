import pandas as pd
import os
from dotenv import load_dotenv

# Remove registros com variável-alvo ausente ou com quantidade excessiva de valores ausentes nas variáveis preditoras
def remover_registros_incompletos(
    df: pd.DataFrame,
    variaveis_desconsideradas: list,
    limite_ausencias: int,
    variavel_alvo: str = "Abandono_Escola"
):
    
    df_copia = df.copy()

    if variavel_alvo not in df_copia.columns:
        raise ValueError(
            f"A variável-alvo '{variavel_alvo}' não existe no DataFrame."
        )

    variaveis_ignoradas = [
        variavel
        for variavel in variaveis_desconsideradas
        if variavel in df_copia.columns
    ]

    # Variáveis utilizadas para contar ausência.
    # A variável-alvo também é excluída desta contagem.
    variaveis_analise = [
        variavel
        for variavel in df_copia.columns
        if variavel not in variaveis_ignoradas
        and variavel != variavel_alvo
    ]

    # Quantidade de ausências apenas nas variáveis preditoras
    quantidade_ausencias = (
        df_copia[variaveis_analise]
        .isna()
        .sum(axis=1)
    )

    alvo_ausente = df_copia[variavel_alvo].isna()

    excesso_ausencias = (
        quantidade_ausencias >= limite_ausencias
    )

    registros_para_remover = (
        alvo_ausente |
        excesso_ausencias
    )

    # Estatísticas
    total_original = len(df_copia)

    removidos_alvo = alvo_ausente.sum()

    removidos_ausencias = excesso_ausencias.sum()

    removidos_ambos = (
        alvo_ausente &
        excesso_ausencias
    ).sum()

    total_removido = registros_para_remover.sum()

    df_filtrado = df_copia.loc[
        ~registros_para_remover
    ].copy()

    relatorio = {
        "total_original": int(total_original),
        "removidos_alvo_ausente": int(removidos_alvo),
        "removidos_excesso_ausencias": int(removidos_ausencias),
        "removidos_por_ambos": int(removidos_ambos),
        "total_removido": int(total_removido),
        "percentual_removido": round(
            total_removido / total_original * 100,
            2
        ),
        "total_final": int(len(df_filtrado))
    }

    return df_filtrado, relatorio

variaveis_desconsideradas = [
    "Categoria_Socioeconomica",
    "Categoria_Ensino"
]

load_dotenv()

caminho_csv = os.getenv("dataset_NaN")
caminho_csv_normalizado = os.path.normpath(caminho_csv)

df = pd.read_csv(caminho_csv_normalizado, encoding="utf-8", sep=";")

df_filtrado, relatorio = remover_registros_incompletos(
    df=df,
    variaveis_desconsideradas=variaveis_desconsideradas,
    limite_ausencias=9,
    variavel_alvo="Abandono_Escola"
)

df_filtrado.to_csv("dataset_registros_removidos.csv", index=False, encoding="utf-8-sig",sep=";")

print("=" * 60)
print("RELATÓRIO DE REMOÇÃO DE REGISTROS")
print("=" * 60)

for chave, valor in relatorio.items():
    print(f"{chave}: {valor:,}")