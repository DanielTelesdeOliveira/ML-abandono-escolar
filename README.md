# Predição de Abandono Escolar no Ensino Público com Técnicas de Aprendizado de Máquina

Trabalho de Conclusão de Curso — Pontifícia Universidade Católica de São Paulo (PUC-SP)

## Sobre o projeto

Este repositório reúne os artefatos produzidos durante o desenvolvimento do trabalho de conclusão de curso voltado para a criação de um modelo preditivo de abandono escolar. O trabalho investiga se respostas ao questionário contextual do **Saeb 2023** permitem identificar estudantes do **ensino médio da rede pública do estado de São Paulo** com histórico de abandono escolar.

- **Variável-alvo:** questão `TX_RESP_Q20` do questionário do aluno.
  - `0` — nunca abandonou a escola
  - `1` — abandonou uma ou mais vezes
- **Filtro:** `IN_PUBLICA == 1` e `ID_UF == 35` (São Paulo).

> **Atenção:** os modelos indicam associação estatística com um histórico **já declarado** de abandono. Eles não foram validados para prever abandono futuro e não devem ser usados sozinhos para tomar decisões sobre estudantes.

## Estrutura do repositório

```
.
├── python/          Scripts de pré-processamento, análise exploratória e experimentos
├── notebooks/       Pipeline completo de modelagem 
├── aplicacao/       Demonstrador desktop do modelo final
└── latex/           Texto do TCC (modelo abnTeX2)
```

### `python/` — scripts

| Pasta | Conteúdo |
|---|---|
| `pre_processamento/mapeamento/` | `filtrar_e_mapear.py` filtra a rede pública de SP, decodifica as respostas pelo dicionário do INEP e renomeia as colunas. `transformar_nan.py` converte `BRANCO`/`NULO` em `NaN` e a idade em número. |
| `pre_processamento/valores_ausentes/` | Remoção de registros com muitas ausências e imputação por MICE (`miceforest.py`) e por moda (`moda.py`). |
| `pre_processamento/codificacao/` | Definição dos tipos das variáveis, ordem das categorias ordinais e codificação. |
| `investigacao_dados_ausentes/` | Indicadores de ausência e testes (qui-quadrado e regressão logística) para avaliar o mecanismo dos dados faltantes. |
| `EDA/` | Análise exploratória: distribuições, valores ausentes, associação por V de Cramér e informação mútua, comparação antes e depois da imputação. |
| `experimentos/balanceamento_classes/` | Comparação de cinco regressões logísticas com e sem variáveis demográficas, avaliando desempenho e disparidades entre grupos. Tem README próprio. |

### `notebooks/` — pipeline de modelagem

`pipeline_ml.ipynb` executa todo o fluxo de classificação no ambiente do Google Colab. Dentro de cada fold da validação cruzada, as etapas rodam em um `Pipeline` do imbalanced-learn:

1. Imputação (MICE para parte das variáveis, moda para as demais)
2. Balanceamento com SMOTEN, aplicado só no treino de cada fold
3. Codificação das variáveis categóricas
4. Modelo: Regressão Logística, Random Forest ou XGBoost

O notebook também faz busca de hiperparâmetros com Random Search e escolhe o limiar de decisão pelo F2-score. 

### `aplicacao/` — demonstrador

Aplicação desktop offline (Tkinter) em que o usuário responde 15 perguntas e recebe a probabilidade estimada pelo modelo.

| Arquivo | Função |
|---|---|
| `aplicacao.py` | Interface gráfica |
| `inferencia.py` | Carrega o modelo e calcula a probabilidade |
| `treinar.py` | Treina e exporta o modelo (`modelo.json`) direto do ZIP do Saeb |
| `gerar_campos.py` | Gera `campos.json` com as alternativas oficiais do dicionário |
| `modelo.json` | Coeficientes e categorias do modelo; não contém dados de alunos |
| `LEIA-ME.txt` | Instruções para o usuário final do executável |

### `latex/` — documentação do TCC

Escrito com a classe `dcomp-abntex2`, uma adaptação do abnTeX2. O arquivo principal é `Modelo-TCC 1-DCOMP.tex`, e os capítulos ficam em `Conteudo/`:

1. Introdução
2. Revisão de Literatura
3. Métodos
4. Análise Exploratória de Dados
5. Resultados e Discussões
6. Interface Gráfica
7. Conclusão

A lista de pacotes LaTeX necessários está em `latex/README.md`. O projeto também compila no Overleaf.

## Dados

Os microdados **não estão no repositório** por causa do tamanho. Baixe o Saeb 2023 no portal do INEP:

<https://www.gov.br/inep/pt-br/acesso-a-informacao/dados-abertos/microdados/saeb>

São usados o arquivo de alunos do ensino médio (`TS_ALUNO_34EM.csv`) e o dicionário de dados que vem no mesmo ZIP.

## Como executar os scripts

### 1. Ambiente

```bash
python -m venv venv
venv\Scripts\activate          # Windows
# source venv/bin/activate     # Linux/macOS

pip install pandas numpy scikit-learn scipy statsmodels matplotlib seaborn miceforest python-dotenv openpyxl
```

### 2. Arquivo `.env`

Os scripts leem os caminhos dos arquivos de um `.env` na raiz do projeto. Cada variável aponta para o CSV gerado por uma etapa anterior:

```env
dataset_original=caminho/para/TS_ALUNO_34EM.csv
dataset_dictionary_path=caminho/para/dicionario.csv
dataset_filtrado_mapeado=caminho/para/dataset_mapeado_filtrado.csv
dataset_NaN=caminho/para/dataset_mapeado_NaN.csv
dataset_miceforest=caminho/para/dataset_imputado_miceforest.csv
dataset_imputado=caminho/para/dataset_completo.csv
dataset_indicador_ausencia=caminho/para/indicadores_ausencia.csv
```

### 3. Ordem de execução

| Etapa | Script | Lê | Gera |
|---|---|---|---|
| 1 | `pre_processamento/mapeamento/filtrar_e_mapear.py` | `dataset_original`, `dataset_dictionary_path` | `dataset_mapeado_filtrado.csv` |
| 2 | `pre_processamento/mapeamento/transformar_nan.py` | `dataset_filtrado_mapeado` | `dataset_mapeado_NaN.csv` |
| 3 | `pre_processamento/valores_ausentes/imputacao/miceforest.py` | `dataset_NaN` | `dataset_imputado_miceforest.csv` |
| 4 | `pre_processamento/valores_ausentes/imputacao/moda.py` | `dataset_miceforest` | `dataset_completo.csv` |
| — | `investigacao_dados_ausentes/indicadores/criar_indicador_ausencia.py` | `dataset_NaN` | `indicadores_ausencia.csv` |

Os scripts de `EDA/` e `investigacao_dados_ausentes/testes/` só leem esses arquivos e geram gráficos e estatísticas. Podem ser executados em qualquer ordem depois das etapas acima.

### 4. Demonstrador

```bash
cd aplicacao/app
pip install -r requirements-treino.txt
python gerar_campos.py --zip caminho/para/microdados_saeb_2023.zip
python treinar.py --zip caminho/para/microdados_saeb_2023.zip --saida modelo.json
python aplicacao.py
```
