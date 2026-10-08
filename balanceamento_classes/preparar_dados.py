from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import pandas as pd


PREDITORAS = [
    "TX_RESP_Q01", "TX_RESP_Q02", "TX_RESP_Q08", "TX_RESP_Q09",
    "TX_RESP_Q10c", "TX_RESP_Q10e", "TX_RESP_Q19", "TX_RESP_Q23i",
    "TX_RESP_Q21e", "TX_RESP_Q21d", "TX_RESP_Q21c", "TX_RESP_Q21a",
    "TX_RESP_Q23a", "TX_RESP_Q23b", "TX_RESP_Q17", "TX_RESP_Q14",
    "ID_SERIE", "NU_TIPO_NIVEL_INSE",
]

RENOMEAR = {
    "ID_ESCOLA": "id_escola",
    "ID_ALUNO": "id_aluno",
    "TX_RESP_Q01": "genero",
    "TX_RESP_Q02": "idade",
    "TX_RESP_Q08": "escolaridade_mae",
    "TX_RESP_Q09": "escolaridade_pai",
    "TX_RESP_Q10c": "incentivo_estudos_pais",
    "TX_RESP_Q10e": "incentivo_presenca_pais",
    "TX_RESP_Q19": "reprovacao",
    "TX_RESP_Q23i": "incentivo_estudos_professores",
    "TX_RESP_Q21e": "tempo_lazer",
    "TX_RESP_Q21d": "tempo_trabalho_fora",
    "TX_RESP_Q21c": "tempo_trabalho_casa",
    "TX_RESP_Q21a": "tempo_estudos_fora",
    "TX_RESP_Q23a": "interesse_ensino",
    "TX_RESP_Q23b": "motivacao_estudos",
    "TX_RESP_Q17": "idade_inicio_estudos",
    "TX_RESP_Q14": "tempo_viagem_escola",
    "ID_SERIE": "categoria_ensino",
    "NU_TIPO_NIVEL_INSE": "nivel_socioeconomico",
}


def argumentos() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--entrada", type=Path, required=True)
    parser.add_argument("--saida", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = argumentos()
    colunas = ["ID_UF", "IN_PUBLICA", "ID_ESCOLA", "ID_ALUNO", "TX_RESP_Q20", *PREDITORAS]
    args.saida.parent.mkdir(parents=True, exist_ok=True)
    if args.saida.exists():
        args.saida.unlink()
    total = 0
    publicas_sp = 0
    rotulados = 0
    alvo = Counter()
    escolas: set[str] = set()
    alunos: set[str] = set()
    cabecalho = True
    leitor = pd.read_csv(
        args.entrada,
        sep=";",
        usecols=colunas,
        dtype="string",
        keep_default_na=False,
        chunksize=100_000,
        encoding="utf-8-sig",
    )
    for bloco in leitor:
        total += len(bloco)
        bloco = bloco.loc[(bloco["ID_UF"] == "35") & (bloco["IN_PUBLICA"] == "1")].copy()
        publicas_sp += len(bloco)
        bloco = bloco.loc[bloco["TX_RESP_Q20"].isin(["A", "B", "C"])].copy()
        rotulados += len(bloco)
        escolas.update(bloco["ID_ESCOLA"])
        novos = set(bloco["ID_ALUNO"])
        if alunos & novos:
            raise ValueError("ID_ALUNO duplicado")
        alunos.update(novos)
        bloco["abandono"] = bloco["TX_RESP_Q20"].map({"A": 0, "B": 1, "C": 1}).astype("int8")
        alvo.update(bloco["abandono"])
        bloco[PREDITORAS] = bloco[PREDITORAS].replace(["", ".", "*"], pd.NA)
        bloco = bloco[["ID_ESCOLA", "ID_ALUNO", *PREDITORAS, "abandono"]].rename(columns=RENOMEAR)
        bloco.to_csv(
            args.saida,
            mode="wt" if cabecalho else "at",
            header=cabecalho,
            index=False,
            compression="gzip",
            encoding="utf-8",
        )
        cabecalho = False
    resumo = {
        "total_original": total,
        "total_sp_publica": publicas_sp,
        "total_rotulado": rotulados,
        "classe_0": alvo[0],
        "classe_1": alvo[1],
        "escolas": len(escolas),
        "alunos_unicos": len(alunos),
    }
    esperado = (2_091_337, 540_962, 307_132, 294_686, 12_446, 3_858, 307_132)
    obtido = tuple(resumo.values())
    if obtido != esperado:
        raise ValueError({"esperado": esperado, "obtido": obtido})
    args.saida.with_suffix(".json").write_text(json.dumps(resumo, indent=2), encoding="utf-8")
    print(json.dumps(resumo, ensure_ascii=False))


if __name__ == "__main__":
    main()
