"""Lê as alternativas oficiais do dicionário incluído no ZIP do Saeb."""

from __future__ import annotations

import argparse
from io import BytesIO
import json
from pathlib import Path
from zipfile import ZipFile

from openpyxl import load_workbook


CAMPOS = [
    ("escolaridade_mae", "TX_RESP_Q08", "Escolaridade da mãe"),
    ("escolaridade_pai", "TX_RESP_Q09", "Escolaridade do pai"),
    ("incentivo_estudos_pais", "TX_RESP_Q10c", "Incentivo dos responsáveis para estudar"),
    ("incentivo_presenca_pais", "TX_RESP_Q10e", "Incentivo dos responsáveis para ir à escola"),
    ("reprovacao", "TX_RESP_Q19", "Reprovações anteriores"),
    ("idade_inicio_estudos", "TX_RESP_Q17", "Idade em que começou a estudar"),
    ("tempo_viagem_escola", "TX_RESP_Q14", "Tempo até a escola"),
    ("categoria_ensino", "ID_SERIE", "Modalidade do ensino médio"),
    ("tempo_estudos_fora", "TX_RESP_Q21a", "Tempo de estudo fora da escola"),
    ("tempo_trabalho_casa", "TX_RESP_Q21c", "Tempo de trabalho em casa"),
    ("tempo_trabalho_fora", "TX_RESP_Q21d", "Tempo de trabalho fora de casa"),
    ("tempo_lazer", "TX_RESP_Q21e", "Tempo de lazer"),
    ("incentivo_estudos_professores", "TX_RESP_Q23i", "Professores incentivam a estudar"),
    ("interesse_ensino", "TX_RESP_Q23a", "Interesse pelo conteúdo das aulas"),
    ("motivacao_estudos", "TX_RESP_Q23b", "Motivação para usar o que aprendeu"),
]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--zip", dest="arquivo_zip", type=Path, required=True)
    args = parser.parse_args()
    with ZipFile(args.arquivo_zip) as pacote:
        nome = next(n for n in pacote.namelist() if n.endswith("Dicionario_Saeb_2023.xlsx"))
        planilha = load_workbook(BytesIO(pacote.read(nome)), read_only=True, data_only=True)["TS_ALUNO_34EM"]
        opcoes = {}
        variavel = None
        for row in list(planilha.iter_rows(values_only=True))[102:]:
            if row[0]:
                variavel = row[0]
            if variavel and row[5] not in (None, "*", ".") and row[6]:
                opcoes.setdefault(variavel, {})[str(row[5])] = str(row[6]).strip().rstrip(".")
    opcoes["ID_SERIE"] = {
        "12": "Ensino médio tradicional (3ª/4ª série)",
        "13": "Ensino médio integrado (3ª/4ª série)",
    }
    campos = []
    for chave, coluna, rotulo in CAMPOS:
        if not opcoes.get(coluna):
            raise ValueError(f"Sem alternativas para {coluna}")
        campos.append({"chave": chave, "coluna_saeb": coluna, "rotulo": rotulo, "opcoes": opcoes[coluna]})
    destino = Path(__file__).resolve().parent / "campos.json"
    destino.write_text(json.dumps(campos, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"{len(campos)} campos escritos em {destino}")


if __name__ == "__main__":
    main()
