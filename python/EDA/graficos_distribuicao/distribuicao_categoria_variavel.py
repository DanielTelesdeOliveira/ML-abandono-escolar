import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import os
from dotenv import load_dotenv

load_dotenv()

caminho_csv = os.getenv("dataset_filtrado_mapeado")
caminho_csv_normalizado = os.path.normpath(caminho_csv)
dataset = pd.read_csv(caminho_csv_normalizado, sep=';')

dataset["Idade_Aluno"] = dataset["Idade_Aluno"].replace({
    "BRANCO": "Não preenchido.",
    "NULO": "Não preenchido."
})

#count = (dataset["Idade_Aluno"].value_counts().sort_index().mean() * 100)
percentual = (dataset["Idade_Aluno"].value_counts(normalize=True).mul(100))
ordem = [
    'Não preenchido.',
    '16 anos ou menos.',
    '17 anos.',
    '18 anos.',
    '19 anos.',
    '20 anos.',
    '21 anos ou mais.',
]

#ordem = [
#    'Não preenchido.',
#    'Não quero declarar.',
#    'Feminino.',
#    'Masculino.',
#]

percentual = percentual.reindex(ordem)

fig, ax = plt.subplots(figsize=(10, 3))

percentual.plot(
    kind="barh",
    ax=ax
)
ax.set_xlim(0, percentual.max() * 1.08)
# Adicionando os valores nas barras
for i, valor in enumerate(percentual.values):
    ax.text(
        valor + 0.1,
        i,
        f"{valor:.1f}%",
        va="center"
    )

ax.set_xlabel("Quantidade de alunos (%)")
ax.set_ylabel("Idade")

plt.tight_layout()
plt.show()