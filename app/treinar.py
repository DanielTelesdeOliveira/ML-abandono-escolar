"""Treina e exporta o demonstrador usando o CSV diretamente do ZIP do Saeb."""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    fbeta_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from inferencia import probabilidade


ROOT = Path(__file__).resolve().parent
ESQUEMA = json.loads((ROOT / "campos.json").read_text(encoding="utf-8"))
CHAVES = [campo["chave"] for campo in ESQUEMA]
ORIGINAIS = {campo["chave"]: campo["coluna_saeb"] for campo in ESQUEMA}
SEMENTE = 42


def argumentos() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--zip", dest="arquivo_zip", type=Path, required=True)
    parser.add_argument("--saida", type=Path, required=True)
    return parser.parse_args()


def carregar_base(arquivo_zip: Path) -> tuple[pd.DataFrame, pd.Series, pd.Series, dict]:
    colunas = ["ID_UF", "IN_PUBLICA", "ID_ESCOLA", "TX_RESP_Q20", *ORIGINAIS.values()]
    partes = []
    contagem = Counter()
    with ZipFile(arquivo_zip) as bundle:
        nome = next((n for n in bundle.namelist() if n.endswith("/TS_ALUNO_34EM.csv")), None)
        if nome is None:
            raise ValueError("TS_ALUNO_34EM.csv não encontrado no ZIP")
        with bundle.open(nome) as arquivo:
            for bloco in pd.read_csv(
                arquivo, sep=";", usecols=colunas, dtype="string",
                keep_default_na=False, chunksize=100_000, encoding="utf-8-sig",
            ):
                contagem["total"] += len(bloco)
                bloco = bloco.loc[(bloco["ID_UF"] == "35") & (bloco["IN_PUBLICA"] == "1")].copy()
                contagem["sp_publica"] += len(bloco)
                bloco = bloco.loc[bloco["TX_RESP_Q20"].isin(["A", "B", "C"])].copy()
                contagem["rotulados"] += len(bloco)
                contagem["classe_0"] += int((bloco["TX_RESP_Q20"] == "A").sum())
                contagem["classe_1"] += int(bloco["TX_RESP_Q20"].isin(["B", "C"]).sum())
                partes.append(bloco[["ID_ESCOLA", "TX_RESP_Q20", *ORIGINAIS.values()]])
    esperado = (2_091_337, 540_962, 307_132, 294_686, 12_446)
    obtido = tuple(contagem[x] for x in ("total", "sp_publica", "rotulados", "classe_0", "classe_1"))
    if obtido != esperado:
        raise ValueError(f"Base diferente da auditada: {obtido} != {esperado}")
    base = pd.concat(partes, ignore_index=True).rename(columns={v: k for k, v in ORIGINAIS.items()})
    for campo in ESQUEMA:
        chave = campo["chave"]
        validos = set(campo["opcoes"])
        observados = set(base[chave].unique()) - {"", ".", "*"}
        if extras := observados - validos:
            raise ValueError(f"Códigos não mapeados em {chave}: {sorted(extras)}")
    x = base[CHAVES].astype(object).replace({"": np.nan, ".": np.nan, "*": np.nan})
    y = base["TX_RESP_Q20"].isin(["B", "C"]).astype("int8")
    grupos = base["ID_ESCOLA"]
    return x, y, grupos, dict(contagem)


def criar_pipeline() -> Pipeline:
    return Pipeline([
        ("imputacao", SimpleImputer(strategy="most_frequent")),
        ("codificacao", OneHotEncoder(handle_unknown="ignore")),
        ("classificador", LogisticRegression(
            solver="liblinear", max_iter=1_000, random_state=SEMENTE,
            class_weight="balanced",
        )),
    ])


def escolher_limiar(real: np.ndarray, estimado: np.ndarray) -> float:
    precisao, sensibilidade, limiares = precision_recall_curve(real, estimado)
    denominador = 4 * precisao[:-1] + sensibilidade[:-1]
    f2 = np.divide(5 * precisao[:-1] * sensibilidade[:-1], denominador,
                   out=np.zeros_like(denominador), where=denominador != 0)
    return float(limiares[int(np.argmax(f2))])


def metricas(real: np.ndarray, estimado: np.ndarray, limiar: float) -> dict:
    previsto = (estimado >= limiar).astype("int8")
    return {
        "n": int(len(real)),
        "positivos": int(np.sum(real)),
        "limiar": limiar,
        "precisao": float(precision_score(real, previsto)),
        "sensibilidade": float(recall_score(real, previsto)),
        "f2": float(fbeta_score(real, previsto, beta=2)),
        "auc_pr": float(average_precision_score(real, estimado)),
        "auc_roc": float(roc_auc_score(real, estimado)),
        "brier": float(brier_score_loss(real, estimado)),
    }


def main() -> None:
    args = argumentos()
    x, y, grupos, contagens = carregar_base(args.arquivo_zip)
    externo = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEMENTE)
    desenvolvimento, teste = next(externo.split(x, y, grupos))
    interno = StratifiedGroupKFold(n_splits=4, shuffle=True, random_state=SEMENTE + 1)
    treino_rel, calibracao_rel = next(interno.split(
        x.iloc[desenvolvimento], y.iloc[desenvolvimento], grupos.iloc[desenvolvimento]
    ))
    treino = desenvolvimento[treino_rel]
    calibracao = desenvolvimento[calibracao_rel]
    if (set(grupos.iloc[treino]) & set(grupos.iloc[calibracao]) or
        set(grupos.iloc[treino]) & set(grupos.iloc[teste]) or
        set(grupos.iloc[calibracao]) & set(grupos.iloc[teste])):
        raise ValueError("Escola repetida entre treino, calibração e teste")

    pipeline = criar_pipeline().fit(x.iloc[treino], y.iloc[treino])
    escore_cal = pipeline.decision_function(x.iloc[calibracao]).reshape(-1, 1)
    calibrador = LogisticRegression(C=1e6, solver="lbfgs", max_iter=1_000)
    calibrador.fit(escore_cal, y.iloc[calibracao])
    prob_cal = calibrador.predict_proba(escore_cal)[:, 1]
    limiar = escolher_limiar(y.iloc[calibracao].to_numpy(), prob_cal)
    escore_teste = pipeline.decision_function(x.iloc[teste]).reshape(-1, 1)
    prob_teste = calibrador.predict_proba(escore_teste)[:, 1]
    imp = pipeline.named_steps["imputacao"]
    cod = pipeline.named_steps["codificacao"]
    clf = pipeline.named_steps["classificador"]
    pesos = clf.coef_[0]
    campos = []
    pos = 0
    for i, spec in enumerate(ESQUEMA):
        categorias = [str(v) for v in cod.categories_[i]]
        campo = dict(spec)
        campo["imputar"] = str(imp.statistics_[i])
        campo["pesos"] = {categoria: float(pesos[pos + j]) for j, categoria in enumerate(categorias)}
        campos.append(campo)
        pos += len(categorias)
    assert pos == len(pesos)
    modelo = {
        "versao_formato": 1,
        "titulo": "Associação com histórico declarado de abandono escolar",
        "escopo": "Saeb 2023; ensino médio público do estado de São Paulo",
        "aviso": "O indicador se refere a histórico declarado de abandono. Não estima abandono futuro.",
        "campos": campos,
        "intercepto": float(clf.intercept_[0]),
        "calibracao": {
            "coeficiente": float(calibrador.coef_[0, 0]),
            "intercepto": float(calibrador.intercept_[0]),
        },
        "limiar": limiar,
        "contagens": contagens,
        "avaliacao_teste": metricas(y.iloc[teste].to_numpy(), prob_teste, limiar),
    }
    for rel, i in enumerate(teste[:100]):
        respostas = x.iloc[i].to_dict()
        calculada = probabilidade(modelo, respostas)
        if not np.isclose(calculada, prob_teste[rel], rtol=0, atol=1e-12):
            raise ValueError(f"Divergência na inferência leve: {calculada} != {prob_teste[rel]}")
    args.saida.parent.mkdir(parents=True, exist_ok=True)
    args.saida.write_text(json.dumps(modelo, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({
        "contagens": contagens,
        "treino": len(treino), "calibracao": len(calibracao), "teste": len(teste),
        "metricas_teste": modelo["avaliacao_teste"],
        "brier_sem_calibracao": float(brier_score_loss(
            y.iloc[teste], pipeline.predict_proba(x.iloc[teste])[:, 1]
        )),
        "paridade_inferencia": "100 exemplos passaram",
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
