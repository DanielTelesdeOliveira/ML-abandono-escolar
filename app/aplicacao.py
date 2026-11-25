"""Janela offline para demonstrar o modelo do Saeb 2023."""

from __future__ import annotations

from pathlib import Path
import sys
import tkinter as tk
from tkinter import ttk

from inferencia import carregar_modelo, probabilidade


def caminho_modelo() -> Path:
    pasta = Path(sys.executable).resolve().parent if getattr(sys, "frozen", False) else Path(__file__).resolve().parent
    return pasta / "modelo.json"


def main() -> None:
    modelo = carregar_modelo(caminho_modelo())
    janela = tk.Tk()
    janela.title("Saeb 2023 — histórico de abandono")
    janela.geometry("820x690")
    janela.minsize(650, 520)

    base = ttk.Frame(janela, padding=20)
    base.pack(fill="both", expand=True)
    ttk.Label(base, text="Histórico de abandono escolar", font=("Segoe UI", 17, "bold")).pack(anchor="w")
    ttk.Label(base, text="Ensino médio público de São Paulo · Saeb 2023", font=("Segoe UI", 10)).pack(anchor="w", pady=(2, 12))

    area = ttk.Frame(base)
    area.pack(fill="both", expand=True)
    canvas = tk.Canvas(area, highlightthickness=0, borderwidth=0)
    barra = ttk.Scrollbar(area, orient="vertical", command=canvas.yview)
    formulario = ttk.Frame(canvas)
    formulario.bind("<Configure>", lambda _: canvas.configure(scrollregion=canvas.bbox("all")))
    identificador = canvas.create_window((0, 0), window=formulario, anchor="nw")
    canvas.bind("<Configure>", lambda e: canvas.itemconfigure(identificador, width=e.width))
    canvas.configure(yscrollcommand=barra.set)
    canvas.pack(side="left", fill="both", expand=True)
    barra.pack(side="right", fill="y")
    canvas.bind_all("<MouseWheel>", lambda e: canvas.yview_scroll(-int(e.delta / 120), "units"))

    seletores = {}
    for i, campo in enumerate(modelo["campos"]):
        linha = ttk.Frame(formulario)
        linha.pack(fill="x", pady=5)
        ttk.Label(linha, text=campo["rotulo"], width=41).pack(side="left", anchor="w")
        escolha = ttk.Combobox(linha, values=list(campo["opcoes"].values()), state="readonly", width=48)
        escolha.pack(side="left", fill="x", expand=True)
        seletores[campo["chave"]] = escolha

    resultado = tk.StringVar(value="Preencha os campos e selecione Avaliar.")
    detalhe = tk.StringVar(value="")
    botoes = ttk.Frame(base)
    botoes.pack(fill="x", pady=(12, 5))

    def avaliar() -> None:
        respostas = {}
        for campo in modelo["campos"]:
            seletor = seletores[campo["chave"]]
            texto = seletor.get()
            if not texto:
                resultado.set("Preencha todos os campos para avaliar.")
                detalhe.set("")
                seletor.focus_set()
                return
            respostas[campo["chave"]] = next(codigo for codigo, rotulo in campo["opcoes"].items() if rotulo == texto)
        try:
            valor = probabilidade(modelo, respostas)
        except ValueError as erro:
            resultado.set(str(erro))
            detalhe.set("")
            return
        resultado.set(f"Associação estimada com histórico de abandono: {valor:.1%}")
        detalhe.set("Resultado estatístico para perfis semelhantes na amostra avaliada.")

    def limpar() -> None:
        for seletor in seletores.values():
            seletor.set("")
        resultado.set("Preencha os campos e selecione Avaliar.")
        detalhe.set("")
        canvas.yview_moveto(0)

    ttk.Button(botoes, text="Avaliar", command=avaliar).pack(side="left")
    ttk.Button(botoes, text="Limpar", command=limpar).pack(side="left", padx=8)
    ttk.Label(base, textvariable=resultado, font=("Segoe UI", 11, "bold")).pack(anchor="w", pady=(7, 0))
    ttk.Label(base, textvariable=detalhe).pack(anchor="w", pady=(2, 0))
    ttk.Label(base, text=modelo["aviso"], foreground="#555555", wraplength=750).pack(anchor="w", pady=(10, 0))
    janela.mainloop()


if __name__ == "__main__":
    main()
