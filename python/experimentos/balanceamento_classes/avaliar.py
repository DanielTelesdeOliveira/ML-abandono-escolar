from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, fbeta_score, precision_recall_curve, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


SEMENTE = 42
PREDITORAS = [
    "genero", "idade", "escolaridade_mae", "escolaridade_pai",
    "incentivo_estudos_pais", "incentivo_presenca_pais", "reprovacao",
    "incentivo_estudos_professores", "tempo_lazer", "tempo_trabalho_fora",
    "tempo_trabalho_casa", "tempo_estudos_fora", "interesse_ensino",
    "motivacao_estudos", "idade_inicio_estudos", "tempo_viagem_escola",
    "categoria_ensino", "nivel_socioeconomico",
]
MODELOS = {
    "completo": PREDITORAS,
    "sem_idade": [c for c in PREDITORAS if c != "idade"],
    "sem_demografia_direta": [c for c in PREDITORAS if c not in {"genero", "idade", "nivel_socioeconomico"}],
    "sem_idade_reprovacao": [c for c in PREDITORAS if c not in {"idade", "reprovacao"}],
    "sem_demografia_reprovacao": [c for c in PREDITORAS if c not in {"genero", "idade", "nivel_socioeconomico", "reprovacao"}],
}
MAPA_GENERO = {"A": "Masculino", "B": "Feminino", "C": "Não quer declarar"}
MAPA_IDADE = {"A": "16 anos ou menos", "B": "17 anos", "C": "18 anos", "D": "19 anos", "E": "20 anos", "F": "21 anos ou mais"}
MAPA_RACA = {"A": "Branca", "B": "Preta", "C": "Parda", "D": "Amarela", "E": "Indígena", "F": "Não quer declarar"}
COMPARACOES = {
    "genero_grupo": [("Masculino", "Feminino")],
    "raca_grupo": [("Preta", "Branca"), ("Parda", "Branca")],
    "idade_grupo": [("19 anos", "17 anos"), ("20 anos", "17 anos")],
    "inse_grupo": [("INSE I-III", "INSE VI-VIII")],
}


def argumentos() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--microdados", type=Path, required=True)
    parser.add_argument("--saida", type=Path, required=True)
    return parser.parse_args()


def modelo() -> Pipeline:
    return Pipeline([
        ("imputacao", SimpleImputer(strategy="most_frequent")),
        ("codificacao", OneHotEncoder(handle_unknown="ignore")),
        ("classificador", LogisticRegression(solver="liblinear", max_iter=1_000, random_state=SEMENTE, class_weight="balanced")),
    ])


def limiar_f2(real: pd.Series, probabilidade: np.ndarray) -> float:
    precisao, recall, limiares = precision_recall_curve(real, probabilidade)
    denominador = 4 * precisao[:-1] + recall[:-1]
    f2 = np.divide(5 * precisao[:-1] * recall[:-1], denominador, out=np.zeros_like(denominador), where=denominador != 0)
    return float(limiares[int(np.argmax(f2))])


def carregar_raca(base: pd.DataFrame, microdados: Path) -> pd.Series:
    chaves = set(zip(base["id_escola"], base["id_aluno"]))
    partes = []
    leitor = pd.read_csv(
        microdados,
        sep=";",
        usecols=["ID_UF", "IN_PUBLICA", "ID_ESCOLA", "ID_ALUNO", "TX_RESP_Q04"],
        dtype="string",
        keep_default_na=False,
        chunksize=150_000,
        encoding="utf-8-sig",
    )
    for bloco in leitor:
        bloco = bloco.loc[(bloco["ID_UF"] == "35") & (bloco["IN_PUBLICA"] == "1")]
        mascara = [(e, a) in chaves for e, a in zip(bloco["ID_ESCOLA"], bloco["ID_ALUNO"])]
        partes.append(bloco.loc[mascara, ["ID_ESCOLA", "ID_ALUNO", "TX_RESP_Q04"]])
    raca = pd.concat(partes, ignore_index=True).rename(columns={"ID_ESCOLA": "id_escola", "ID_ALUNO": "id_aluno", "TX_RESP_Q04": "raca"})
    if raca.duplicated(["id_escola", "id_aluno"]).any():
        raise ValueError("Chave de raça duplicada")
    return base[["id_escola", "id_aluno"]].merge(raca, on=["id_escola", "id_aluno"], validate="one_to_one")["raca"]


def taxa_falso_positivo(real: np.ndarray, previsto: np.ndarray) -> float:
    negativos = real == 0
    return float(np.mean(previsto[negativos] == 1))


def main() -> None:
    args = argumentos()
    args.saida.mkdir(parents=True, exist_ok=True)
    base = pd.read_csv(args.base, compression="gzip", dtype={"id_escola": "string", "id_aluno": "string"})
    if (len(base), int(base["abandono"].sum()), base["id_escola"].nunique()) != (307_132, 12_446, 3_858):
        raise ValueError("Base diferente da auditada")
    base["raca"] = carregar_raca(base, args.microdados)
    base["genero_grupo"] = base["genero"].map(MAPA_GENERO).fillna("Ausente")
    base["idade_grupo"] = base["idade"].map(MAPA_IDADE).fillna("Ausente")
    base["raca_grupo"] = base["raca"].map(MAPA_RACA).fillna("Ausente")
    inse = pd.to_numeric(base["nivel_socioeconomico"], errors="coerce")
    base["inse_grupo"] = np.select([inse <= 3, inse <= 5, inse <= 8], ["INSE I-III", "INSE IV-V", "INSE VI-VIII"], default="Ausente")
    y = base["abandono"].astype("int8")
    grupos = base["id_escola"]
    externo = list(StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEMENTE).split(base, y, grupos))
    resultados = {}
    previsoes = {}
    for nome, colunas in MODELOS.items():
        probabilidade = np.full(len(base), np.nan)
        previsto = np.full(len(base), -1, dtype="int8")
        limiares = []
        for dobra, (treino, teste) in enumerate(externo, 1):
            escolas_treino = set(grupos.iloc[treino])
            escolas_teste = set(grupos.iloc[teste])
            if escolas_treino & escolas_teste:
                raise ValueError("Escola presente no treino e no teste")
            x_treino = base.iloc[treino][colunas]
            y_treino = y.iloc[treino]
            g_treino = grupos.iloc[treino]
            interno = StratifiedGroupKFold(n_splits=4, shuffle=True, random_state=SEMENTE + dobra)
            desenvolvimento, validacao = next(interno.split(x_treino, y_treino, g_treino))
            seletor = modelo().fit(x_treino.iloc[desenvolvimento], y_treino.iloc[desenvolvimento])
            limiar = limiar_f2(y_treino.iloc[validacao], seletor.predict_proba(x_treino.iloc[validacao])[:, 1])
            ajustado = modelo().fit(x_treino, y_treino)
            probabilidade[teste] = ajustado.predict_proba(base.iloc[teste][colunas])[:, 1]
            previsto[teste] = (probabilidade[teste] >= limiar).astype("int8")
            limiares.append(limiar)
        if np.isnan(probabilidade).any() or np.any(previsto < 0):
            raise ValueError("Previsões incompletas")
        resultados[nome] = {
            "preditoras": len(colunas),
            "f2": float(fbeta_score(y, previsto, beta=2)),
            "recall": float(recall_score(y, previsto)),
            "precisao": float(precision_score(y, previsto)),
            "pr_auc": float(average_precision_score(y, probabilidade)),
            "roc_auc": float(roc_auc_score(y, probabilidade)),
            "limiar_medio": float(np.mean(limiares)),
        }
        previsoes[nome] = previsto
    disparidades = []
    for nome, previsto in previsoes.items():
        for coluna, pares in COMPARACOES.items():
            for grupo_a, grupo_b in pares:
                taxas = {}
                for grupo in [grupo_a, grupo_b]:
                    mascara = base[coluna].eq(grupo).to_numpy()
                    taxas[grupo] = taxa_falso_positivo(y.to_numpy()[mascara], previsto[mascara])
                disparidades.append({
                    "modelo": nome,
                    "atributo": coluna,
                    "grupo_a": grupo_a,
                    "grupo_b": grupo_b,
                    "diferenca_fpr": taxas[grupo_a] - taxas[grupo_b],
                })
    saida = {
        "contagens": {"alunos": len(base), "positivos": int(y.sum()), "escolas": int(grupos.nunique())},
        "modelos": resultados,
        "disparidades": disparidades,
    }
    (args.saida / "resultados.json").write_text(json.dumps(saida, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(resultados, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
