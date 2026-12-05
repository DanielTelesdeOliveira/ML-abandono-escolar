"""Inferência leve para o modelo de regressão logística exportado em JSON."""

from __future__ import annotations

import json
import math
from pathlib import Path


def carregar_modelo(caminho: str | Path) -> dict:
    modelo = json.loads(Path(caminho).read_text(encoding="utf-8"))
    if modelo.get("versao_formato") != 1:
        raise ValueError("Formato de modelo desconhecido")
    return modelo


def _sigmoide(valor: float) -> float:
    if valor >= 0:
        parcela = math.exp(-valor)
        return 1.0 / (1.0 + parcela)
    parcela = math.exp(valor)
    return parcela / (1.0 + parcela)


def probabilidade(modelo: dict, respostas: dict[str, str]) -> float:
    pontuacao = modelo["intercepto"]
    for campo in modelo["campos"]:
        chave = campo["chave"]
        resposta = respostas.get(chave)
        if resposta is None or resposta in ("", ".", "*") or (isinstance(resposta, float) and math.isnan(resposta)):
            resposta = campo["imputar"]
        if str(resposta) not in campo["opcoes"]:
            raise ValueError(f"Resposta inválida para {campo['rotulo']}")
        pontuacao += campo["pesos"].get(str(resposta), 0.0)
    ajuste = modelo["calibracao"]
    return _sigmoide(ajuste["coeficiente"] * pontuacao + ajuste["intercepto"])
